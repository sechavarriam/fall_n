#ifndef FALL_N_SRC_ANALYSIS_MULTISCALE_ANALYSIS_HH
#define FALL_N_SRC_ANALYSIS_MULTISCALE_ANALYSIS_HH

// =============================================================================
//  MultiscaleAnalysis — FE² coupling driver between a macro solver and a
//  set of local subscale models
// =============================================================================
//
//  Owns the staggered coupling protocol for a beam-to-continuum FE² problem:
//  it advances a checkpointable macro solver, drives one local model per
//  coupling site through the injected executor, homogenises each site's
//  response (force + tangent + reference strain), and iterates the two-way
//  fixed point with a configurable relaxation policy and convergence check.
//  Rollback/restart is provided through RestartBundle (macro + local
//  checkpoints and the last converged responses).
//
//  All collaborators are injected at compile time through concepts:
//    - MacroSolverT   : a CheckpointableSteppableSolver (e.g. NonlinearAnalysis)
//    - MacroBridgeT   : extracts macro kinematics / injects section response
//    - LocalModelT    : a LocalModelAdapter (section-specialised subscale model)
//    - ExecutorT      : serial or parallel dispatch over the coupling sites
//
// =============================================================================

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "CouplingStrategy.hh"
#include "HomogenizedTangentFiniteDifference.hh"
#include "LocalSubproblemRuntime.hh"
#include "MicroSolveExecutor.hh"
#include "SectionTangentAlgebra.hh"
#include "MultiscaleModel.hh"
#include <fall_n/solve/Steppable.hh>
#include "../reconstruction/FieldTransfer.hh"
#include "../reconstruction/SectionOperatorValidationNorm.hh"

namespace fall_n::fe2 {

template <solve::Checkpointable MacroSolverT,
          typename MacroBridgeT,
          LocalModelAdapter LocalModelT,
          typename ExecutorT = SerialExecutor>
class Analysis {
    static_assert(!std::is_same_v<std::remove_cvref_t<ExecutorT>, OpenMPExecutor>
                      || thread_safe_local<std::remove_cvref_t<LocalModelT>>,
                  "OpenMPExecutor runs local models concurrently and PETSc is not thread "
                  "safe: use SerialExecutor, or set thread_safe_local<L> = true for a local "
                  "model that makes no PETSc calls");

    using ModelT = CoupledModel<MacroBridgeT, LocalModelT>;
    using MacroCheckpointT = typename std::remove_cvref_t<MacroSolverT>::checkpoint_type;
    using LocalCheckpointT = typename std::remove_cvref_t<LocalModelT>::checkpoint_type;

public:
    struct Checkpoint {
        MacroCheckpointT macro{};
        std::vector<LocalCheckpointT> locals{};
        std::vector<SectionResponse> responses{};
        std::vector<SectionResponse> accepted{};
        std::size_t num_steps{0};
        bool valid{false};
    };

private:
    ModelT model_;
    MacroSolverT* macro_solver_{nullptr};
    ExecutorT executor_{};

    std::unique_ptr<CouplingAlgorithm>   algorithm_;
    std::unique_ptr<CouplingConvergence> convergence_;
    std::unique_ptr<detail::Relaxer>    relaxation_;
    //  One relaxation instance per coupling site.  Stateless policies behave
    //  exactly as before; stateful ones (Aitken) need the separation so the
    //  history of one site never overwrites the history of another.
    mutable std::vector<std::unique_ptr<detail::Relaxer>> site_relaxations_{};

    [[nodiscard]] detail::Relaxer& site_relaxation_(std::size_t site) const
    {
        if (site_relaxations_.size() <= site) {
            site_relaxations_.resize(site + 1);
        }
        if (!site_relaxations_[site]) {
            site_relaxations_[site] = relaxation_->clone();
        }
        return *site_relaxations_[site];
    }

    int    coupling_start_step_{0};
    double section_width_{0.30};
    double section_height_{0.30};
    double tangent_perturbation_{1.0e-6};
    TangentMode local_tangent_computation_mode_{
        TangentMode::condensed};
    FdTangentOptions
        local_fd_tangent_settings_{};
    Norm force_residual_norm_{
        Norm::state_weighted};
    Norm tangent_residual_norm_{
        Norm::state_weighted};
    bool predictor_admissibility_filter_enabled_{false};
    double predictor_min_symmetric_eigenvalue_{0.0};
    int predictor_admissibility_backtrack_attempts_{0};
    double predictor_admissibility_backtrack_factor_{0.5};
    int macro_step_cutback_attempts_{0};
    double macro_step_cutback_factor_{0.5};
    int one_way_micro_cutback_attempts_{0};
    double one_way_micro_cutback_factor_{0.5};
    double one_way_micro_cutback_min_increment_{0.0};
    int macro_failure_backtrack_attempts_{0};
    double macro_failure_backtrack_factor_{0.5};
    AdaptiveRelaxation site_adaptive_relaxation_{};
    Regularization two_way_tangent_regularization_{};
    JumpLimit two_way_feedback_limiter_{};
    GapLimit two_way_force_feedback_limiter_{};
    Recovery two_way_failure_recovery_policy_{};
    int hybrid_window_steps_{0};
    int hybrid_success_steps_{0};
    std::size_t analysis_steps_{0};

    CouplingReport last_report_{};
    std::vector<SectionResponse> last_responses_{};
    std::vector<SectionResponse> last_converged_responses_{};
    // Reference stiffness of the components of each site's section tangent,
    // taken at the first regularization of that site (strain_scale); it makes
    // the tangent floors independent of the unit system. Kept across
    // checkpoint restores of the same analysis object.
    std::vector<std::optional<StrainScale>> tangent_scales_{};
    detail::Runtime<LocalModelT> local_runtime_{};

    [[nodiscard]] static double force_gap_(
        const SectionResponse& a,
        const SectionResponse& b)
    {
        const double denom =
            std::max({1.0, a.forces.norm(), b.forces.norm()});
        return (a.forces - b.forces).norm() / denom;
    }

    [[nodiscard]] static std::pair<double, double>
    symmetric_eigen_bounds_(
        const Eigen::Matrix<double, 6, 6>& tangent)
    {
        const auto sym = 0.5 * (tangent + tangent.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(sym);
        if (eig.info() != Eigen::Success) {
            return {0.0, 0.0};
        }
        return {eig.eigenvalues()[0], eig.eigenvalues()[5]};
    }

    // Stiffness scale of site `site`: set at its first regularization from the
    // reference tangent when there is one, else from the response itself.
    const StrainScale& tangent_scale_(
        std::size_t site,
        const SectionResponse& response,
        const SectionResponse* reference)
    {
        if (tangent_scales_.size() <= site) {
            tangent_scales_.resize(site + 1);
        }
        auto& scale = tangent_scales_[site];
        if (!scale) {
            scale = strain_scale(reference != nullptr ? reference->tangent : response.tangent);
        }
        return *scale;
    }

    void regularize_two_way_tangent_(
        std::size_t site,
        SectionResponse& response,
        const SectionResponse* reference)
    {
        const auto mode = two_way_tangent_regularization_.mode;
        if (mode == Regularizer::none) {
            return;
        }
        const StrainScale& scale = tangent_scale_(site, response, reference);

        const auto tangent_before = response.tangent;
        const auto forces_before = response.forces;
        auto tangent = tangent_before;

        if ((mode == Regularizer::blend ||
             mode == Regularizer::blend_spectral) &&
            reference != nullptr)
        {
            const double alpha = std::clamp(
                two_way_tangent_regularization_.blend_alpha, 0.0, 1.0);
            tangent = alpha * tangent + (1.0 - alpha) * reference->tangent;
        }

        if (mode == Regularizer::spectral_floor ||
            mode == Regularizer::blend_spectral)
        {
            tangent = floor_spectrum(
                tangent, scale,
                two_way_tangent_regularization_.negative_floor,
                two_way_tangent_regularization_.positive_floor);
        }

        if (mode == Regularizer::secant_column) {
            // Each component is compared with a fraction of its own reference
            // stiffness, never with a scale built from the other components.
            const double ratio = std::max(
                0.0, two_way_tangent_regularization_.positive_floor);
            for (int j = 0; j < 6; ++j) {
                const double positive_floor = ratio * scale[j];
                const bool valid_column =
                    response.tangent_column_valid[static_cast<std::size_t>(j)];
                const bool finite_column = tangent.col(j).allFinite();
                const double current_diag = tangent(j, j);
                const bool weak_diag =
                    !std::isfinite(current_diag) ||
                    std::abs(current_diag) <
                        std::max(positive_floor, 1.0e-12);
                if (valid_column && finite_column && !weak_diag) {
                    continue;
                }

                double floor_value = std::max(positive_floor, 1.0e-12);
                if (std::isfinite(tangent_before(j, j))) {
                    floor_value =
                        std::max(floor_value, std::abs(tangent_before(j, j)));
                }
                if (reference != nullptr &&
                    std::isfinite(reference->tangent(j, j))) {
                    floor_value = std::max(
                        floor_value, std::abs(reference->tangent(j, j)));
                }
                if (std::isfinite(response.strain_ref[j]) &&
                    std::abs(response.strain_ref[j]) > 1.0e-14 &&
                    std::isfinite(response.forces[j])) {
                    floor_value = std::max(
                        floor_value,
                        std::abs(response.forces[j] / response.strain_ref[j]));
                }

                tangent.col(j).setZero();
                tangent(j, j) = floor_value;
                response.tangent_column_valid[static_cast<std::size_t>(j)] =
                    true;
                response.tangent_column_central[static_cast<std::size_t>(j)] =
                    false;
            }
        }

        const double delta = (tangent - tangent_before).norm();
        if (delta <= 0.0) {
            return;
        }

        const double denom = std::max(1.0, tangent_before.norm());
        const auto pre_bounds = symmetric_eigen_bounds_(tangent_before);
        response.tangent = tangent;
        response.forces = forces_before;
        response.consistent = false;
        response.regularized = true;
        switch (mode) {
            case Regularizer::blend:
                response.correction =
                    Correction::blend;
                break;
            case Regularizer::spectral_floor:
                response.correction =
                    Correction::spectral_floor;
                break;
            case Regularizer::blend_spectral:
                response.correction =
                    Correction::blend_spectral;
                break;
            case Regularizer::secant_column:
                response.correction =
                    Correction::secant_column;
                break;
            case Regularizer::none:
                break;
        }
        response.tangent_regularization_pre_min_symmetric_eigenvalue =
            pre_bounds.first;
        response.tangent_regularization_pre_max_symmetric_eigenvalue =
            pre_bounds.second;
        response.tangent_regularization_relative_change = delta / denom;
        response.tangent_regularization_force_delta_norm =
            (response.forces - forces_before).norm();
        refresh_spectrum(response);
        response.tangent_regularization_post_min_symmetric_eigenvalue =
            response.tangent_min_symmetric_eigenvalue;
        response.tangent_regularization_post_max_symmetric_eigenvalue =
            response.tangent_max_symmetric_eigenvalue;
    }

    void limit_two_way_feedback_gap_(
        SectionResponse& response,
        const SectionResponse* accepted_reference) const
    {
        if (!two_way_feedback_limiter_.enabled ||
            accepted_reference == nullptr)
        {
            return;
        }

        const double limit =
            std::max(0.0, two_way_feedback_limiter_.limit);
        if (limit <= 0.0) {
            return;
        }

        const double gap = force_gap_(response, *accepted_reference);
        if (!std::isfinite(gap) || gap <= limit) {
            return;
        }

        double alpha = limit / gap;
        alpha = std::clamp(
            alpha, two_way_feedback_limiter_.min_alpha, 1.0);
        if (alpha >= 1.0) {
            return;
        }

        detail::blend(response, *accepted_reference, alpha);
        response.correction =
            Correction::jump_limiter;
        response.consistent = false;
        refresh_spectrum(response);
    }

    void limit_two_way_force_gap_to_macro_(
        SectionResponse& response,
        const SectionState& macro_state) const
    {
        if (!two_way_force_feedback_limiter_.enabled) {
            return;
        }

        const double limit =
            std::max(0.0, two_way_force_feedback_limiter_.limit);
        if (limit <= 0.0) {
            return;
        }

        const auto scales = residual_scales_(force_residual_norm_, macro_state);
        const auto metrics = compute_section_vector_validation_metrics(
            macro_state.forces, response.forces, scales);
        const double gap =
            std::max(metrics.relative_gap, metrics.max_component_gap);
        if (!std::isfinite(gap) || gap <= limit) {
            return;
        }

        double alpha = limit / gap;
        alpha = std::clamp(
            alpha, two_way_force_feedback_limiter_.min_alpha, 1.0);
        if (alpha >= 1.0) {
            return;
        }

        const auto forces_before = response.forces;
        response.forces =
            macro_state.forces + alpha * (response.forces - macro_state.forces);
        for (int i = 0; i < 6; ++i) {
            const auto index = static_cast<std::size_t>(i);
            const double scale = scales.vector[index];
            if (!(std::isfinite(scale) && std::abs(scale) > 1.0e-30)) {
                continue;
            }
            const double lhs = macro_state.forces[i] * scale;
            const double rhs = response.forces[i] * scale;
            const double denom = std::max(1.0, std::abs(lhs));
            const double max_delta = limit * denom;
            const double delta = rhs - lhs;
            if (std::abs(delta) <= max_delta) {
                continue;
            }
            const double clipped =
                lhs + std::copysign(max_delta, delta);
            response.forces[i] = clipped / scale;
        }
        response.correction =
            Correction::gap_limiter;
        response.regularized = true;
        response.consistent = false;
        response.tangent_regularization_force_delta_norm =
            (response.forces - forces_before).norm();
        refresh_spectrum(response);
    }

    [[nodiscard]] SectionOperatorValidationScales residual_scales_(
        Norm norm,
        const SectionState& macro_state) const
    {
        return make_section_operator_validation_scales(
            norm,
            section_width_,
            section_height_,
            macro_state.strain,
            macro_state.forces);
    }

    static void initialize_report_norms_(CouplingReport& report,
                                         Norm force_norm,
                                         Norm tangent_norm)
    {
        report.force_norm = force_norm;
        report.tangent_norm = tangent_norm;
        report.attempted_state_valid = false;
        report.attempted_macro_step = 0;
        report.attempted_macro_time = 0.0;
        report.adaptive_relaxation_applied = false;
        report.adaptive_relaxation_attempts = 0;
        report.adaptive_relaxation_min_alpha = 1.0;
        report.predictor_admissibility_filter_applied = false;
        report.predictor_admissibility_satisfied = true;
        report.predictor_admissibility_attempts = 0;
        report.predictor_admissibility_last_alpha = 1.0;
        report.regime = Regime::strict;
        report.feedback = Feedback::none;
        report.hybrid_active = false;
        report.hybrid_reason.clear();
        report.hybrid_retried_with_cleared_feedback = false;
        report.replay_status.clear();
        report.force_jump = 0.0;
        report.return_ready = false;
        report.macro_step_cutback_attempts = 0;
        report.macro_step_cutback_succeeded = false;
        report.macro_step_cutback_last_factor = 1.0;
        report.macro_step_cutback_initial_increment = 0.0;
        report.macro_step_cutback_last_increment = 0.0;
        report.one_way_micro_cutback_attempts = 0;
        report.one_way_micro_cutback_succeeded = false;
        report.one_way_micro_cutback_last_factor = 1.0;
        report.one_way_micro_cutback_initial_increment = 0.0;
        report.one_way_micro_cutback_last_increment = 0.0;
        report.one_way_micro_cutback_failed_submodels = 0;
        report.predictor_inadmissible_sites.clear();
        report.records.clear();
    }

    void capture_macro_solver_diagnostics_()
    {
        if constexpr (requires(const MacroSolverT& solver) {
                          { solver.converged_reason() };
                      }) {
            last_report_.macro_solver_reason =
                static_cast<int>(macro_solver_->converged_reason());
        }
        if constexpr (requires(const MacroSolverT& solver) {
                          { solver.num_iter() };
                      }) {
            last_report_.macro_solver_iterations =
                static_cast<int>(macro_solver_->num_iter());
        }
        if constexpr (requires(const MacroSolverT& solver) {
                          { solver.residual_norm() } -> std::convertible_to<double>;
                      }) {
            last_report_.macro_solver_function_norm =
                macro_solver_->residual_norm();
        }
    }

    void capture_attempted_macro_state_()
    {
        last_report_.attempted_state_valid = true;
        last_report_.attempted_macro_time = macro_solver_->time();
        if constexpr (requires(MacroSolverT& solver) {
                          { solver.num_steps() } -> std::convertible_to<int>;
                      }) {
            last_report_.attempted_macro_step = macro_solver_->num_steps();
        }
    }

    [[nodiscard]] double force_residual_metric_(
        const SectionState& macro_state,
        const SectionResponse& response,
        std::array<double, 6>* component_scales = nullptr,
        double* max_component_gap = nullptr) const
    {
        const auto scales = residual_scales_(force_residual_norm_, macro_state);
        const auto metrics = compute_section_vector_validation_metrics(
            macro_state.forces, response.forces, scales);
        if (component_scales) {
            *component_scales = metrics.component_scales;
        }
        if (max_component_gap) {
            *max_component_gap = metrics.max_component_gap;
        }
        return metrics.relative_gap;
    }

    [[nodiscard]] double tangent_residual_metric_(
        const SectionState& macro_state,
        const SectionResponse& current,
        const SectionResponse& previous,
        std::array<double, 6>* row_scales = nullptr,
        std::array<double, 6>* column_scales = nullptr,
        double* max_column_gap = nullptr) const
    {
        const auto scales =
            residual_scales_(tangent_residual_norm_, macro_state);
        const auto metrics = compute_section_operator_validation_metrics(
            current.tangent, previous.tangent, scales);
        if (row_scales) {
            *row_scales = metrics.row_scales;
        }
        if (column_scales) {
            *column_scales = metrics.column_scales;
        }
        if (max_column_gap) {
            *max_column_gap = metrics.max_column_gap;
        }
        return metrics.relative_gap;
    }

    [[nodiscard]] static bool is_hard_failure_(ResponseStatus status)
    {
        return status == ResponseStatus::not_ready
            || status == ResponseStatus::solve_failed
            || status == ResponseStatus::invalid_operator;
    }

    static void accumulate_response_diagnostics_(
        CouplingReport& report,
        const SectionResponse& response)
    {
        if (is_hard_failure_(response.status)) {
            ++report.num_failed;
            report.failed_sites.push_back(response.site);
        }

        if (response.regularized) {
            ++report.num_regularized;
            report.regularized = true;
        }
    }

    [[nodiscard]] static double max_force_gap_(
        const std::vector<SectionResponse>& a,
        const std::vector<SectionResponse>& b)
    {
        if (a.size() != b.size()) {
            return std::numeric_limits<double>::infinity();
        }

        double gap = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double denom =
                std::max({1.0, a[i].forces.norm(), b[i].forces.norm()});
            gap = std::max(gap, (a[i].forces - b[i].forces).norm() / denom);
        }
        return gap;
    }

    [[nodiscard]] bool is_predictor_response_admissible_(
        const SectionResponse& response) const
    {
        return response.tangent_min_symmetric_eigenvalue
            >= predictor_min_symmetric_eigenvalue_;
    }

    [[nodiscard]] bool predictor_is_admissible_(
        const std::vector<SectionResponse>& responses,
        std::vector<Site>* inadmissible_sites = nullptr) const
    {
        bool admissible = true;
        if (inadmissible_sites) {
            inadmissible_sites->clear();
        }

        for (const auto& response : responses) {
            if (!is_predictor_response_admissible_(response)) {
                admissible = false;
                if (inadmissible_sites) {
                    inadmissible_sites->push_back(response.site);
                }
            }
        }
        return admissible;
    }

    [[nodiscard]] std::vector<SectionResponse>
    predictor_admissibility_baseline_(
        const std::vector<SectionResponse>& predictor,
        const std::vector<SectionResponse>& baseline) const
    {
        if (baseline.size() == model_.num_sites()) {
            return baseline;
        }

        if (predictor.size() != model_.num_sites()) {
            return {};
        }

        auto zero_baseline = predictor;
        for (auto& response : zero_baseline) {
            response.forces.setZero();
            response.tangent.setZero();
            response.consistent = true;
            refresh_spectrum(response);
        }
        return zero_baseline;
    }

    void apply_predictor_admissibility_filter_(
        std::vector<SectionResponse>& predictor,
        const std::vector<SectionResponse>& baseline)
    {
        last_report_.predictor_inadmissible_sites.clear();
        last_report_.predictor_admissibility_satisfied = true;

        if (!predictor_admissibility_filter_enabled_
            || predictor.size() != model_.num_sites())
        {
            return;
        }

        if (predictor_is_admissible_(
                predictor, &last_report_.predictor_inadmissible_sites))
        {
            return;
        }

        const auto original_inadmissible_sites =
            last_report_.predictor_inadmissible_sites;

        last_report_.predictor_admissibility_filter_applied = true;
        last_report_.predictor_admissibility_satisfied = false;

        if (baseline.size() != model_.num_sites()) {
            return;
        }

        auto filtered = predictor;
        for (int attempt = 1;
             attempt <= predictor_admissibility_backtrack_attempts_;
             ++attempt)
        {
            const double alpha = std::pow(
                predictor_admissibility_backtrack_factor_, attempt);
            filtered = predictor;
            for (std::size_t i = 0; i < filtered.size(); ++i) {
                detail::blend(filtered[i], baseline[i], alpha);
            }
            last_report_.predictor_admissibility_attempts = attempt;
            last_report_.predictor_admissibility_last_alpha = alpha;

            if (predictor_is_admissible_(
                    filtered, &last_report_.predictor_inadmissible_sites))
            {
                predictor = std::move(filtered);
                last_report_.predictor_inadmissible_sites =
                    original_inadmissible_sites;
                last_report_.predictor_admissibility_satisfied = true;
                return;
            }
        }

        predictor = std::move(filtered);
        last_report_.predictor_inadmissible_sites = original_inadmissible_sites;
    }

    void set_macro_trial_mode_(bool enabled)
    {
        if constexpr (solve::TrialControllable<MacroSolverT>) {
            macro_solver_->set_commit_rule(!enabled);
        }

        if constexpr (requires(MacroSolverT& solver, bool flag) {
                          solver.set_observer_notifications(flag);
                      }) {
            macro_solver_->set_observer_notifications(!enabled);
        }
    }

    void restore_previous_injection_()
    {
        if (last_converged_responses_.size() == model_.num_sites()) {
            for (const auto& response : last_converged_responses_) {
                model_.bridge().inject(response);
            }
            return;
        }

        for (const auto& site : model_.sites()) {
            model_.bridge().clear(site);
        }
    }

    [[nodiscard]] bool should_couple_this_step_() const
    {
        return model_.num_sites() > 0
            && static_cast<int>(analysis_steps_) + 1 >= coupling_start_step_;
    }

    void sync_local_runtime_report_()
    {
        local_runtime_.populate_report(last_report_);
    }

    void finalize_local_models_(
        double time,
        const std::vector<SectionResponse>* accepted_responses =
            nullptr)
    {
        local_runtime_.resize(model_.num_sites());
        for (std::size_t i = 0; i < model_.num_sites(); ++i) {
            auto& local_model = model_.locals()[i];
            local_model.commit_trial_state();
            local_model.set_auto_commit(true);
            local_model.end_of_step(time);
            if (accepted_responses != nullptr &&
                i < accepted_responses->size())
            {
                auto macro_state =
                    model_.bridge().extract(
                        model_.site(i));
                local_runtime_.save_accepted(
                    i,
                    local_model,
                    (*accepted_responses)[i],
                    macro_state);
            }
        }
    }

    void inject_or_clear_(
        const std::vector<SectionResponse>& responses)
    {
        if (responses.size() == model_.num_sites()) {
            for (const auto& response : responses) {
                model_.bridge().inject(response);
            }
            return;
        }

        for (const auto& site : model_.sites()) {
            model_.bridge().clear(site);
        }
    }

    void configure_local_tangent_policy_(LocalModelT& local_model) const
    {
        if constexpr (requires(LocalModelT& lm, TangentMode mode) {
                          lm.set_tangent_computation_mode(mode);
                      }) {
            local_model.set_tangent_computation_mode(
                local_tangent_computation_mode_);
        }
        if constexpr (requires(
                          LocalModelT& lm,
                          FdTangentOptions settings) {
                          lm.set_finite_difference_tangent_settings(settings);
                      }) {
            local_model.set_finite_difference_tangent_settings(
                local_fd_tangent_settings_);
        }
    }

    //  Feed the local model the macro kinematics: two-face path by default;
    //  when the local model requests interior element-layer planes (layers
    //  mode) and the bridge can sample arbitrary stations, transfer the full
    //  section-plane profile instead.  Both capabilities are detected by
    //  concept, so local models / bridges without the API compile the
    //  historical two-face path unchanged.
    void update_local_model_kinematics_(LocalModelT& local_model,
                                        std::size_t site_index)
    {
        const auto element_id = model_.site(site_index).element_id;

        if constexpr (
            requires(LocalModelT& lm,
                     std::span<const SectionKinematics> kins) {
                { lm.uses_interior_kinematics() }
                    -> std::convertible_to<bool>;
                { lm.kinematic_sample_stations() }
                    -> std::convertible_to<std::vector<double>>;
                lm.update_kinematics_profile(kins);
            }
            && requires(MacroBridgeT& bridge,
                        std::span<const double> stations) {
                { bridge.extract_profile(
                      std::size_t{}, stations) }
                    -> std::convertible_to<std::vector<SectionKinematics>>;
            })
        {
            if (local_model.uses_interior_kinematics()) {
                const auto stations = local_model.kinematic_sample_stations();
                const auto kins =
                    model_.bridge().extract_profile(
                        element_id, std::span<const double>{stations});
                local_model.update_kinematics_profile(
                    std::span<const SectionKinematics>{kins});
                return;
            }
        }

        const auto ek =
            model_.bridge().extract_ends(element_id);
        local_model.update_kinematics(ek.face_a, ek.face_b);
    }

    [[nodiscard]] bool macro_solver_supports_increment_control_() const
    {
        if constexpr (requires(MacroSolverT& solver, double dp) {
                          { solver.time_step() }
                              -> std::convertible_to<double>;
                          solver.set_time_step(dp);
                      }) {
            return true;
        } else {
            return false;
        }
    }

    [[nodiscard]] bool macro_solver_supports_time_step_control_() const
    {
        if constexpr (requires(MacroSolverT& solver, double dt) {
                          { solver.time_step() }
                              -> std::convertible_to<double>;
                          solver.set_time_step(dt);
                      }) {
            return true;
        } else {
            return false;
        }
    }

    [[nodiscard]] double macro_solver_current_increment_() const
    {
        if constexpr (requires(MacroSolverT& solver) {
                          { solver.time_step() }
                              -> std::convertible_to<double>;
                      }) {
            return macro_solver_->time_step();
        } else if constexpr (requires(MacroSolverT& solver) {
                                 { solver.time_step() }
                                     -> std::convertible_to<double>;
                             }) {
            return macro_solver_->time_step();
        } else {
            return 0.0;
        }
    }

    void macro_solver_set_increment_(double increment)
    {
        if (!(increment > 0.0)) {
            return;
        }
        if constexpr (requires(MacroSolverT& solver, double dt) {
                          solver.set_time_step(dt);
                      }) {
            macro_solver_->set_time_step(increment);
        } else if constexpr (requires(MacroSolverT& solver, double dp) {
                                 solver.set_time_step(dp);
                             }) {
            macro_solver_->set_time_step(increment);
        }
    }

    [[nodiscard]] bool macro_solver_supports_one_way_cutback_() const
    {
        return macro_solver_supports_time_step_control_()
            || macro_solver_supports_increment_control_();
    }

    void solve_locals_once_(double time,
                            std::vector<SectionResponse>& responses,
                            int& failed_submodels)
    {
        local_runtime_.resize(model_.num_sites());
        local_runtime_.reset_records();
        responses.resize(model_.num_sites());
        failed_submodels = 0;
        last_report_.num_failed = 0;
        last_report_.failure_messages.assign(
            model_.num_sites(), {});

        executor_.for_each(model_.num_sites(), [&](std::size_t i) {
            auto response = SectionResponse{};
            response.site = model_.site(i);
            try {
                auto& local_model = model_.locals()[i];
                const auto macro_state =
                    model_.bridge().extract(
                        model_.site(i));
                if (!local_runtime_.should_solve(i, macro_state)) {
                    responses[i] = local_runtime_.inactive_response(
                        i,
                        model_.site(i),
                        macro_state);
                    return;
                }

                const bool restored_seed =
                    local_runtime_.restore_seed(i, local_model);
                local_model.set_auto_commit(true);
                configure_local_tangent_policy_(local_model);

                update_local_model_kinematics_(local_model, i);
                if constexpr (requires(LocalModelT& lm,
                                        const SectionState& state) {
                                  lm.update_macro_section_state(state);
                              }) {
                    local_model.update_macro_section_state(macro_state);
                }

                const auto solve_t0 = std::chrono::steady_clock::now();
                auto result = local_model.solve_step(time);
                const auto solve_t1 = std::chrono::steady_clock::now();
                response = local_model.section_response(
                    section_width_, section_height_, tangent_perturbation_);
                response.site = model_.site(i);
                refresh_spectrum(response);
                bool converged = true;
                if constexpr (requires { result.converged; }) {
                    if (!result.converged) {
                        response.status = ResponseStatus::solve_failed;
                        converged = false;
                    }
                }
                (void)restored_seed;
                local_runtime_.record_solve_attempt(
                    i,
                    std::chrono::duration<double>(
                        solve_t1 - solve_t0).count(),
                    converged);
            } catch (const std::exception& ex) {
                if (i < last_report_.failure_messages.size()) {
                    last_report_.failure_messages[i] = ex.what();
                }
                response.status = ResponseStatus::solve_failed;
                local_runtime_.record_solve_attempt(i, 0.0, false);
            } catch (...) {
                if (i < last_report_.failure_messages.size()) {
                    last_report_.failure_messages[i] =
                        "unknown local-model exception";
                }
                response.status = ResponseStatus::solve_failed;
                local_runtime_.record_solve_attempt(i, 0.0, false);
            }
            responses[i] = response;
        });

        last_report_.failed_sites.clear();
        last_report_.num_regularized = 0;
        last_report_.regularized = false;
        for (const auto& response : responses) {
            accumulate_response_diagnostics_(last_report_, response);
        }
        sync_local_runtime_report_();
        failed_submodels = last_report_.num_failed;
    }

    bool perform_macro_only_step_()
    {
        set_macro_trial_mode_(false);

        last_report_ = CouplingReport{};
        initialize_report_norms_(
            last_report_, force_residual_norm_, tangent_residual_norm_);
        last_responses_.clear();
        last_report_.coupling = algorithm_->mode();
        last_report_.num_iter = 1;
        last_report_.stop_reason =
            StopReason::uncoupled;

        const bool ok = macro_solver_->step();
        capture_macro_solver_diagnostics_();
        if (ok) {
            capture_attempted_macro_state_();
        }
        last_report_.converged = ok;
        if (!ok) {
            last_report_.stop_reason =
                StopReason::macro_failed;
        }
        if (ok) {
            ++analysis_steps_;
        }
        return ok;
    }

    bool perform_one_way_downscaling_()
    {
        last_report_ = CouplingReport{};
        initialize_report_norms_(
            last_report_, force_residual_norm_, tangent_residual_norm_);
        last_responses_.clear();
        last_report_.coupling = Coupling::one_way;
        last_report_.regime = Regime::one_way;
        last_report_.feedback = Feedback::cleared;
        last_report_.replay_status = "active";
        last_report_.num_iter = 1;
        last_report_.stop_reason =
            StopReason::one_way;

        set_macro_trial_mode_(false);
        const auto macro_checkpoint = macro_solver_->checkpoint();
        std::vector<LocalCheckpointT> local_step_checkpoints;
        local_step_checkpoints.reserve(model_.num_sites());
        for (auto& local_model : model_.locals()) {
            local_step_checkpoints.push_back(local_model.capture_checkpoint());
        }

        const double nominal_increment = macro_solver_current_increment_();
        const bool cutback_supported =
            macro_solver_supports_one_way_cutback_()
            && nominal_increment > 0.0;
        const int max_cutback_attempts =
            cutback_supported ? std::max(0, one_way_micro_cutback_attempts_)
                              : 0;
        const double cutback_factor =
            std::clamp(one_way_micro_cutback_factor_, 0.0, 1.0);
        const double min_increment =
            one_way_micro_cutback_min_increment_ > 0.0
                ? one_way_micro_cutback_min_increment_
                : 0.0;
        const auto restore_step_start = [&]() {
            macro_solver_->restore(macro_checkpoint);
            for (std::size_t i = 0;
                 i < model_.num_sites() &&
                 i < local_step_checkpoints.size();
                 ++i)
            {
                model_.locals()[i].restore_checkpoint(
                    local_step_checkpoints[i]);
                model_.locals()[i].set_auto_commit(true);
            }
            set_macro_trial_mode_(false);
            inject_or_clear_({});
        };

        double requested_increment = nominal_increment;
        bool attempted_micro_failure = false;
        int failed_submodels_before_retry = 0;

        for (int attempt = 0; attempt <= max_cutback_attempts; ++attempt) {
            if (attempt > 0) {
                restore_step_start();
                const double factor = std::pow(cutback_factor, attempt);
                requested_increment = nominal_increment * factor;
                if (min_increment > 0.0) {
                    requested_increment =
                        std::max(min_increment, requested_increment);
                }
                if (!(requested_increment > 0.0)
                    || requested_increment >=
                           macro_solver_current_increment_() *
                               (1.0 - 1.0e-12))
                {
                    break;
                }
                macro_solver_set_increment_(requested_increment);
                last_report_.one_way_micro_cutback_attempts = attempt;
                last_report_.one_way_micro_cutback_last_factor = factor;
                last_report_.one_way_micro_cutback_last_increment =
                    requested_increment;
            } else {
                inject_or_clear_({});
                if (cutback_supported) {
                    last_report_.one_way_micro_cutback_initial_increment =
                        nominal_increment;
                    last_report_.one_way_micro_cutback_last_increment =
                        nominal_increment;
                }
            }

            if (!macro_solver_->step()) {
                capture_macro_solver_diagnostics_();
                last_report_.converged = false;
                last_report_.stop_reason =
                    StopReason::macro_failed;
                if (attempt > 0) {
                    last_report_.rolled_back = true;
                    restore_step_start();
                }
                return false;
            }
            capture_macro_solver_diagnostics_();
            capture_attempted_macro_state_();

            auto t0 = std::chrono::steady_clock::now();
            std::vector<SectionResponse> responses;
            solve_locals_once_(macro_solver_->time(),
                               responses,
                               last_report_.num_failed);
            last_responses_ = responses;

            if (last_report_.num_failed == 0) {
                finalize_local_models_(macro_solver_->time(), &responses);
                sync_local_runtime_report_();
                auto t1 = std::chrono::steady_clock::now();
                last_report_.local_seconds +=
                    std::chrono::duration<double>(t1 - t0).count();
                last_report_.converged = true;
                last_report_.stop_reason =
                    StopReason::one_way;
                if (attempted_micro_failure) {
                    last_report_.one_way_micro_cutback_succeeded = true;
                    last_report_.one_way_micro_cutback_failed_submodels =
                        failed_submodels_before_retry;
                    last_report_.replay_status =
                        "one_way_micro_cutback_recovered";
                }
                ++analysis_steps_;
                return true;
            }

            attempted_micro_failure = true;
            failed_submodels_before_retry =
                std::max(failed_submodels_before_retry,
                         last_report_.num_failed);
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                model_.locals()[i].restore_checkpoint(
                    local_step_checkpoints[i]);
                model_.locals()[i].set_auto_commit(true);
            }
            sync_local_runtime_report_();
            auto t1 = std::chrono::steady_clock::now();
            last_report_.local_seconds +=
                std::chrono::duration<double>(t1 - t0).count();

            if (attempt >= max_cutback_attempts ||
                !cutback_supported ||
                cutback_factor <= 0.0 ||
                (min_increment > 0.0 &&
                 requested_increment <= min_increment * (1.0 + 1.0e-12)))
            {
                break;
            }
        }

        last_report_.converged = false;
        last_report_.stop_reason =
            StopReason::local_failed;
        last_report_.one_way_micro_cutback_failed_submodels =
            failed_submodels_before_retry;
        if (attempted_micro_failure && max_cutback_attempts > 0) {
            last_report_.replay_status =
                "one_way_micro_cutback_failed";
        }
        return false;
    }

    bool perform_lagged_feedback_()
    {
        last_report_ = CouplingReport{};
        initialize_report_norms_(
            last_report_, force_residual_norm_, tangent_residual_norm_);
        last_responses_.clear();
        last_report_.coupling = Coupling::lagged;
        last_report_.num_iter = 1;
        last_report_.stop_reason =
            StopReason::lagged_done;

        set_macro_trial_mode_(false);
        if (!macro_solver_->step()) {
            capture_macro_solver_diagnostics_();
            last_report_.converged = false;
            last_report_.stop_reason =
                StopReason::macro_failed;
            return false;
        }
        capture_macro_solver_diagnostics_();
        capture_attempted_macro_state_();

        auto t0 = std::chrono::steady_clock::now();
        std::vector<SectionResponse> responses;
        solve_locals_once_(macro_solver_->time(),
                           responses,
                           last_report_.num_failed);
        last_responses_ = responses;

        last_report_.force_residuals_rel.assign(model_.num_sites(), 0.0);
        last_report_.force_component_residuals_rel.assign(
            model_.num_sites(), 0.0);
        last_report_.tangent_residuals_rel.assign(model_.num_sites(), 0.0);
        last_report_.tangent_column_residuals_rel.assign(
            model_.num_sites(), 0.0);
        last_report_.tangent_min_symmetric_eigenvalues.assign(
            model_.num_sites(), 0.0);
        last_report_.tangent_max_symmetric_eigenvalues.assign(
            model_.num_sites(), 0.0);
        last_report_.tangent_traces.assign(
            model_.num_sites(), 0.0);
        last_report_.tangent_nonpositive_diagonal_counts.assign(
            model_.num_sites(), 0);
        last_report_.force_scales.assign(
            model_.num_sites(),
            std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
        last_report_.row_scales.assign(
            model_.num_sites(),
            std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
        last_report_.column_scales.assign(
            model_.num_sites(),
            std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});

        for (std::size_t i = 0; i < model_.num_sites(); ++i) {
            auto macro_state =
                model_.bridge().extract(model_.site(i));
            responses[i].strain_ref = macro_state.strain;
            model_.bridge().inject(responses[i]);
            last_report_.force_residuals_rel[i] = force_residual_metric_(
                macro_state,
                responses[i],
                &last_report_.force_scales[i],
                &last_report_.force_component_residuals_rel[i]);
            last_report_.tangent_min_symmetric_eigenvalues[i] =
                responses[i].tangent_min_symmetric_eigenvalue;
            last_report_.tangent_max_symmetric_eigenvalues[i] =
                responses[i].tangent_max_symmetric_eigenvalue;
            last_report_.tangent_traces[i] =
                responses[i].tangent_trace;
            last_report_.tangent_nonpositive_diagonal_counts[i] =
                responses[i].tangent_nonpositive_diagonal_entries;
            last_report_.max_force_residual_rel =
                std::max(last_report_.max_force_residual_rel,
                         last_report_.force_residuals_rel[i]);
            last_report_.max_force_component_residual_rel =
                std::max(last_report_.max_force_component_residual_rel,
                         last_report_.force_component_residuals_rel[i]);
        }

        finalize_local_models_(macro_solver_->time(), &responses);
        sync_local_runtime_report_();
        auto t1 = std::chrono::steady_clock::now();

        last_converged_responses_ = responses;
        last_report_.local_seconds =
            std::chrono::duration<double>(t1 - t0).count();
        last_report_.converged = (last_report_.num_failed == 0);
        if (!last_report_.converged) {
            last_report_.stop_reason =
                StopReason::local_failed;
        }
        if (last_report_.converged) {
            ++analysis_steps_;
        }
        return last_report_.converged;
    }

    bool perform_iterated_two_way_fe2_()
    {
        static_assert(solve::TrialControllable<MacroSolverT>,
            "IteratedTwoWayFE2 requires a macro solver with trial-commit control");

        if (two_way_failure_recovery_policy_.mode ==
            TwoWayFailureRecoveryMode::OneWayOnly)
        {
            const bool ok = perform_one_way_downscaling_();
            last_report_.regime = Regime::one_way;
            last_report_.feedback = Feedback::cleared;
            last_report_.hybrid_active = false;
            last_report_.replay_status =
                ok ? "one_way_only_completed" : "one_way_only_failed";
            return ok;
        }

        last_report_ = CouplingReport{};
        initialize_report_norms_(
            last_report_, force_residual_norm_, tangent_residual_norm_);
        last_responses_.clear();
        last_report_.coupling = Coupling::two_way;
        last_report_.regime = Regime::strict;
        last_report_.feedback = Feedback::current;
        last_report_.hybrid_window_steps = hybrid_window_steps_;
        last_report_.hybrid_success_steps = hybrid_success_steps_;
        last_report_.num_iter = 0;
        last_report_.stop_reason = StopReason::not_run;

        const auto macro_checkpoint = macro_solver_->checkpoint();
        const double macro_step_start_time = macro_solver_->time();
        double macro_trial_increment = 0.0;
        bool macro_trial_increment_available = false;
        if constexpr (requires(MacroSolverT& solver) {
                          { solver.time_step() }
                              -> std::convertible_to<double>;
                      }) {
            macro_trial_increment = macro_solver_->time_step();
            macro_trial_increment_available = macro_trial_increment > 0.0;
        }
        const double macro_nominal_increment = macro_trial_increment;
        const double macro_step_target_time =
            macro_step_start_time
            + (macro_trial_increment_available ? macro_trial_increment : 0.0);
        std::vector<LocalCheckpointT> local_checkpoints;
        local_runtime_.resize(model_.num_sites());
        local_runtime_.reset_records();
        local_checkpoints.reserve(model_.num_sites());
        for (auto& local_model : model_.locals()) {
            local_model.set_auto_commit(false);
            local_checkpoints.push_back(local_model.capture_checkpoint());
        }

        std::vector<SectionResponse> predictor = last_converged_responses_;
        std::vector<SectionResponse> current(model_.num_sites());
        std::vector<SectionResponse> macro_success_baseline =
            last_converged_responses_;

        set_macro_trial_mode_(true);

        bool accepted = false;
        bool staggered_macro_failed = false;
        const int max_iter = std::max(2, algorithm_->max_iterations());
        std::vector<double> previous_iteration_force_residuals(
            model_.num_sites(),
            std::numeric_limits<double>::quiet_NaN());

        for (int iter = 0; iter < max_iter; ++iter) {
            last_report_.num_iter = iter + 1;

            std::vector<SectionResponse> active_predictor = predictor;
            const auto predictor_baseline =
                predictor_admissibility_baseline_(
                    active_predictor, macro_success_baseline);
            apply_predictor_admissibility_filter_(
                active_predictor, predictor_baseline);
            auto try_macro_step = [&](
                                      const std::vector<SectionResponse>&
                                          candidate,
                                      double requested_increment) -> bool {
                macro_solver_->restore(macro_checkpoint);
                if constexpr (requires(MacroSolverT& solver, double dp) {
                                  solver.set_time_step(dp);
                              }) {
                    if (requested_increment > 0.0) {
                        macro_solver_->set_time_step(requested_increment);
                    }
                }
                inject_or_clear_(candidate);
                const auto macro_t0 = std::chrono::steady_clock::now();
                bool ok = false;
                if constexpr (requires(MacroSolverT& solver, double dp) {
                                  { solver.time_step() }
                                      -> std::convertible_to<double>;
                                  solver.set_time_step(dp);
                              }) {
                    if (requested_increment > 0.0
                        && macro_step_target_time > macro_step_start_time)
                    {
                        const auto verdict =
                            macro_solver_->step_to(macro_step_target_time);
                        ok = verdict != solve::StepVerdict::stop
                            && macro_solver_->time()
                                >= macro_step_target_time - 1.0e-12;
                    } else {
                        ok = macro_solver_->step();
                    }
                } else {
                    ok = macro_solver_->step();
                }
                const auto macro_t1 = std::chrono::steady_clock::now();
                last_report_.macro_seconds +=
                    std::chrono::duration<double>(macro_t1 - macro_t0).count();
                capture_macro_solver_diagnostics_();
                return ok;
            };
            auto try_macro_with_cutback =
                [&](const std::vector<SectionResponse>& candidate)
                    -> bool {
                const double initial_increment = macro_trial_increment;
                if (macro_trial_increment_available) {
                    last_report_.macro_step_cutback_initial_increment =
                        macro_nominal_increment;
                    last_report_.macro_step_cutback_last_increment =
                        initial_increment;
                }

                bool ok = try_macro_step(candidate, macro_trial_increment);
                if (ok) {
                    return true;
                }

                if (!macro_trial_increment_available
                    || macro_step_cutback_attempts_ <= 0)
                {
                    return false;
                }

                for (int attempt = 1;
                     attempt <= macro_step_cutback_attempts_;
                     ++attempt)
                {
                    const double factor =
                        std::pow(macro_step_cutback_factor_, attempt);
                    const double reduced_increment =
                        initial_increment * factor;
                    last_report_.macro_step_cutback_attempts = attempt;
                    last_report_.macro_step_cutback_last_factor = factor;
                    last_report_.macro_step_cutback_last_increment =
                        reduced_increment;
                    ok = try_macro_step(candidate, reduced_increment);
                    if (ok) {
                        macro_trial_increment = reduced_increment;
                        last_report_.macro_step_cutback_succeeded = true;
                        return true;
                    }
                }
                return false;
            };

            bool macro_ok = try_macro_with_cutback(active_predictor);

            auto macro_backtrack_baseline = macro_success_baseline;
            if (macro_backtrack_baseline.size() != model_.num_sites()
                && active_predictor.size() == model_.num_sites())
            {
                macro_backtrack_baseline = active_predictor;
                for (auto& response : macro_backtrack_baseline) {
                    response.forces.setZero();
                    response.tangent.setZero();
                    response.consistent = true;
                }
            }

            if (!macro_ok
                && active_predictor.size() == model_.num_sites()
                && macro_backtrack_baseline.size() == model_.num_sites()
                && macro_failure_backtrack_attempts_ > 0)
            {
                for (int attempt = 1;
                     attempt <= macro_failure_backtrack_attempts_;
                     ++attempt)
                {
                    last_report_.macro_backtracking_attempts = attempt;
                    last_report_.macro_backtracking_last_alpha =
                        std::pow(macro_failure_backtrack_factor_, attempt);
                    active_predictor = predictor;
                    for (std::size_t i = 0; i < active_predictor.size(); ++i) {
                        detail::blend(
                            active_predictor[i],
                            macro_backtrack_baseline[i],
                            last_report_.macro_backtracking_last_alpha);
                    }
                    macro_ok = try_macro_with_cutback(active_predictor);
                    if (macro_ok) {
                        last_report_.macro_backtracking_succeeded = true;
                        break;
                    }
                }
            }

            if (!macro_ok) {
                //  NO abortar aquí: el fallo macro de la fase staggered cae a
                //  la MISMA ventana de recuperación que la no-convergencia
                //  (reintento con el último feedback convergido y, si la
                //  política lo permite, con inyección limpia). El return
                //  directo previo hacía inalcanzables la ventana híbrida y su
                //  fallback de inyección limpia exactamente en las reversas,
                //  donde el operador afín congelado del pico vuelve singular
                //  al macro para CUALQUIER dp (colapso de bisección a ancho
                //  cero a 1e-4 del target).
                staggered_macro_failed = true;
                break;
            }
            capture_attempted_macro_state_();
            macro_success_baseline = active_predictor;

            const auto micro_t0 = std::chrono::steady_clock::now();
            executor_.for_each(model_.num_sites(), [&](std::size_t i) {
                current[i] = SectionResponse{};
                current[i].site = model_.site(i);
                try {
                    const auto macro_state =
                        model_.bridge().extract(
                            model_.site(i));
                    if (!local_runtime_.should_solve(i, macro_state)) {
                        current[i] = local_runtime_.inactive_response(
                            i,
                            model_.site(i),
                            macro_state);
                        return;
                    }

                    auto& local_model = model_.locals()[i];
                    local_model.restore_checkpoint(local_checkpoints[i]);
                    configure_local_tangent_policy_(local_model);

                    update_local_model_kinematics_(local_model, i);
                    if constexpr (requires(LocalModelT& lm,
                                            const SectionState& state) {
                                      lm.update_macro_section_state(state);
                                  }) {
                        local_model.update_macro_section_state(macro_state);
                    }

                    const auto solve_t0 = std::chrono::steady_clock::now();
                    auto result =
                        local_model.solve_step(macro_solver_->time());
                    const auto solve_t1 = std::chrono::steady_clock::now();
                    current[i] = local_model.section_response(
                        section_width_, section_height_, tangent_perturbation_);
                    current[i].site = model_.site(i);
                    refresh_spectrum(current[i]);
                    bool converged = true;
                    if constexpr (requires { result.converged; }) {
                        if (!result.converged) {
                            current[i].status = ResponseStatus::solve_failed;
                            converged = false;
                        }
                    }
                    local_runtime_.record_solve_attempt(
                        i,
                        std::chrono::duration<double>(
                            solve_t1 - solve_t0).count(),
                        converged);
                } catch (...) {
                    current[i].status = ResponseStatus::solve_failed;
                    local_runtime_.record_solve_attempt(i, 0.0, false);
                }
            });
            last_responses_ = current;
            const auto micro_t1 = std::chrono::steady_clock::now();
            last_report_.local_seconds +=
                std::chrono::duration<double>(micro_t1 - micro_t0).count();
            sync_local_runtime_report_();

            last_report_.num_failed = 0;
            last_report_.num_regularized = 0;
            last_report_.regularized = false;
            last_report_.failed_sites.clear();
            last_report_.force_residuals_rel.assign(model_.num_sites(), 0.0);
            last_report_.force_component_residuals_rel.assign(
                model_.num_sites(), 0.0);
            last_report_.tangent_residuals_rel.assign(model_.num_sites(), 0.0);
            last_report_.tangent_column_residuals_rel.assign(
                model_.num_sites(), 0.0);
            last_report_.tangent_min_symmetric_eigenvalues.assign(
                model_.num_sites(), 0.0);
            last_report_.tangent_max_symmetric_eigenvalues.assign(
                model_.num_sites(), 0.0);
            last_report_.tangent_traces.assign(
                model_.num_sites(), 0.0);
            last_report_.tangent_nonpositive_diagonal_counts.assign(
                model_.num_sites(), 0);
            last_report_.force_scales.assign(
                model_.num_sites(),
                std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
            last_report_.row_scales.assign(
                model_.num_sites(),
                std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
            last_report_.column_scales.assign(
                model_.num_sites(),
                std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
            last_report_.max_force_residual_rel = 0.0;
            last_report_.max_force_component_residual_rel = 0.0;
            last_report_.max_tangent_residual_rel = 0.0;
            last_report_.max_tangent_column_residual_rel = 0.0;
            std::vector<double> next_iteration_force_residuals(
                model_.num_sites(),
                std::numeric_limits<double>::quiet_NaN());

            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                auto macro_state =
                    model_.bridge().extract(model_.site(i));
                current[i].strain_ref = macro_state.strain;
                current[i].site.frame = macro_state.site.frame;
                int adaptive_attempts = 0;
                double adaptive_alpha = 1.0;
                bool adaptive_applied = false;

                auto update_tangent_metrics = [&]() {
                    if (active_predictor.size() == model_.num_sites()) {
                        last_report_.tangent_residuals_rel[i] =
                            tangent_residual_metric_(
                                macro_state,
                                current[i],
                                active_predictor[i],
                                &last_report_.row_scales[i],
                                &last_report_.column_scales[i],
                                &last_report_.tangent_column_residuals_rel[i]);
                    }
                };
                auto update_force_metrics = [&]() {
                    last_report_.force_residuals_rel[i] =
                        force_residual_metric_(
                            macro_state,
                            current[i],
                            &last_report_.force_scales[i],
                            &last_report_.force_component_residuals_rel[i]);
                };

                if (active_predictor.size() == model_.num_sites()) {
                    const auto tangent_before = current[i].tangent;
                    const auto force_before = current[i].forces;
                    site_relaxation_(i).relax(
                        current[i], active_predictor[i], iter);
                    if ((current[i].tangent - tangent_before).norm() > 0.0
                        || (current[i].forces - force_before).norm() > 0.0)
                    {
                        last_report_.relaxed = true;
                    }
                    update_tangent_metrics();
                } else {
                    // Dampen the very first FE2 predictor as well. Otherwise
                    // the first macro re-solve sees the full micro feedback in
                    // one shot, and the relaxation policy has no chance to act
                    // before a macro divergence.
                    const auto tangent_before = current[i].tangent;
                    const auto force_before = current[i].forces;
                    auto zero_baseline = current[i];
                    zero_baseline.forces.setZero();
                    zero_baseline.tangent.setZero();
                    site_relaxation_(i).relax(current[i], zero_baseline, iter);
                    if ((current[i].tangent - tangent_before).norm() > 0.0
                        || (current[i].forces - force_before).norm() > 0.0)
                    {
                        last_report_.relaxed = true;
                    }
                }

                update_force_metrics();

                const double previous_force_residual =
                    i < previous_iteration_force_residuals.size()
                        ? previous_iteration_force_residuals[i]
                        : std::numeric_limits<double>::quiet_NaN();
                if (site_adaptive_relaxation_.enabled
                    && active_predictor.size() == model_.num_sites()
                    && iter > 0
                    && std::isfinite(previous_force_residual)
                    && previous_force_residual > 0.0
                    && last_report_.force_residuals_rel[i]
                        > site_adaptive_relaxation_.growth_limit
                        * previous_force_residual)
                {
                    SectionResponse best = current[i];
                    double best_force_residual =
                        last_report_.force_residuals_rel[i];
                    const auto once_relaxed = current[i];
                    const auto growth_cap =
                        site_adaptive_relaxation_.growth_limit
                        * previous_force_residual;

                    for (int attempt = 1;
                         attempt <= site_adaptive_relaxation_
                                        .max_cuts;
                         ++attempt)
                    {
                        auto trial = once_relaxed;
                        double alpha = std::pow(
                            site_adaptive_relaxation_.factor,
                            attempt);
                        alpha = std::max(
                            site_adaptive_relaxation_.min_alpha, alpha);
                        detail::blend(
                            trial, active_predictor[i], alpha);
                        const double trial_force_residual =
                            force_residual_metric_(macro_state, trial);
                        if (trial_force_residual < best_force_residual) {
                            best = trial;
                            best_force_residual = trial_force_residual;
                            adaptive_attempts = attempt;
                            adaptive_alpha = alpha;
                            adaptive_applied = true;
                            if (trial_force_residual <= growth_cap) {
                                break;
                            }
                        }
                        if (alpha <= site_adaptive_relaxation_.min_alpha) {
                            break;
                        }
                    }

                    if (adaptive_applied) {
                        current[i] = best;
                        update_tangent_metrics();
                        update_force_metrics();
                        last_report_.adaptive_relaxation_applied = true;
                        last_report_.adaptive_relaxation_attempts +=
                            adaptive_attempts;
                        last_report_.adaptive_relaxation_min_alpha =
                            std::min(
                                last_report_.adaptive_relaxation_min_alpha,
                                adaptive_alpha);
                    }
                }

                const SectionResponse* tangent_reference = nullptr;
                if (active_predictor.size() == model_.num_sites()) {
                    tangent_reference = &active_predictor[i];
                }
                regularize_two_way_tangent_(i, current[i], tangent_reference);
                const SectionResponse* accepted_feedback_reference =
                    nullptr;
                if (last_converged_responses_.size() ==
                        model_.num_sites()
                    && i < last_converged_responses_.size())
                {
                    accepted_feedback_reference = &last_converged_responses_[i];
                }
                limit_two_way_feedback_gap_(
                    current[i], accepted_feedback_reference);
                limit_two_way_force_gap_to_macro_(current[i], macro_state);
                update_tangent_metrics();
                update_force_metrics();

                last_report_.tangent_min_symmetric_eigenvalues[i] =
                    current[i].tangent_min_symmetric_eigenvalue;
                last_report_.tangent_max_symmetric_eigenvalues[i] =
                    current[i].tangent_max_symmetric_eigenvalue;
                last_report_.tangent_traces[i] =
                    current[i].tangent_trace;
                last_report_.tangent_nonpositive_diagonal_counts[i] =
                    current[i].tangent_nonpositive_diagonal_entries;

                accumulate_response_diagnostics_(last_report_, current[i]);

                last_report_.max_force_residual_rel =
                    std::max(last_report_.max_force_residual_rel,
                             last_report_.force_residuals_rel[i]);
                last_report_.max_force_component_residual_rel =
                    std::max(last_report_.max_force_component_residual_rel,
                             last_report_.force_component_residuals_rel[i]);
                last_report_.max_tangent_residual_rel =
                    std::max(last_report_.max_tangent_residual_rel,
                             last_report_.tangent_residuals_rel[i]);
                last_report_.max_tangent_column_residual_rel =
                    std::max(last_report_.max_tangent_column_residual_rel,
                             last_report_.tangent_column_residuals_rel[i]);

                detail::append_record(
                    last_report_,
                    iter + 1,
                    i,
                    macro_state,
                    current[i],
                    previous_force_residual,
                    adaptive_applied,
                    adaptive_attempts,
                    adaptive_alpha,
                    site_relaxation_(i).omega());
                next_iteration_force_residuals[i] =
                    last_report_.force_residuals_rel[i];
            }

            previous_iteration_force_residuals =
                std::move(next_iteration_force_residuals);

            if (last_report_.num_failed > 0) {
                break;
            }

            predictor = current;

            if (last_report_.num_failed == 0
                && convergence_->is_converged(last_report_))
            {
                accepted = true;
                break;
            }

            if (iter == 0) {
                continue;
            }
        }

        auto try_hybrid_observation_window = [&]() -> bool {
            if (two_way_failure_recovery_policy_.mode !=
                TwoWayFailureRecoveryMode::HybridObservationWindow)
            {
                return false;
            }
            if (two_way_failure_recovery_policy_.max_hybrid_steps > 0 &&
                hybrid_window_steps_ >=
                    two_way_failure_recovery_policy_.max_hybrid_steps)
            {
                last_report_.hybrid_reason =
                    "hybrid_max_steps_exhausted";
                return false;
            }

            macro_solver_->restore(macro_checkpoint);
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                model_.locals()[i].restore_checkpoint(
                    local_checkpoints[i]);
                model_.locals()[i].set_auto_commit(true);
            }

            const bool has_last_feedback =
                last_converged_responses_.size() == model_.num_sites();
            if (has_last_feedback) {
                inject_or_clear_(last_converged_responses_);
                last_report_.feedback =
                    Feedback::last_accepted;
            } else {
                inject_or_clear_({});
                last_report_.feedback =
                    Feedback::cleared;
            }

            const auto attempt_hybrid_macro = [&]() -> bool {
                const auto macro_t0 = std::chrono::steady_clock::now();
                bool ok = false;
                if constexpr (requires(MacroSolverT& solver, double dp) {
                                  { solver.time_step() }
                                      -> std::convertible_to<double>;
                                  solver.set_time_step(dp);
                              }) {
                    if (macro_trial_increment > 0.0) {
                        macro_solver_->set_time_step(
                            macro_trial_increment);
                    }
                    if (macro_step_target_time > macro_step_start_time) {
                        const auto verdict =
                            macro_solver_->step_to(macro_step_target_time);
                        ok = verdict != solve::StepVerdict::stop &&
                            macro_solver_->time()
                                >= macro_step_target_time - 1.0e-12;
                    } else {
                        ok = macro_solver_->step();
                    }
                } else {
                    ok = macro_solver_->step();
                }
                const auto macro_t1 = std::chrono::steady_clock::now();
                last_report_.macro_seconds +=
                    std::chrono::duration<double>(macro_t1 - macro_t0)
                        .count();
                capture_macro_solver_diagnostics_();
                return ok;
            };

            bool macro_ok = attempt_hybrid_macro();
            bool used_cleared_feedback = false;

            if (!macro_ok
                && two_way_failure_recovery_policy_
                       .clear_on_failure
                && has_last_feedback)
            {
                used_cleared_feedback = true;
                //  Último recurso: reintenta el paso con la inyección LIMPIA
                //  (constitutiva macro pura en los sitios). Típico en una
                //  reversa donde la tangente condensada refrescada de un RVE
                //  muy fisurado es demasiado degradada para el Newton macro.
                //  Se reporta como ClearedOneWay; los locales siguen
                //  evolucionando abajo, así que el acople puede reengancharse
                //  en el paso siguiente.
                macro_solver_->restore(macro_checkpoint);
                inject_or_clear_({});
                last_report_.feedback =
                    Feedback::cleared;
                last_report_.hybrid_reason =
                    "hybrid_macro_failed_retried_with_cleared_feedback";
                last_report_.hybrid_retried_with_cleared_feedback = true;
                macro_ok = attempt_hybrid_macro();
            }

            if (!macro_ok) {
                macro_solver_->restore(macro_checkpoint);
                restore_previous_injection_();
                return false;
            }

            capture_attempted_macro_state_();
            macro_solver_->commit();
            set_macro_trial_mode_(false);

            if (two_way_failure_recovery_policy_.evolve_locals) {
                //  Evoluciona los locales bajo el estado macro COMITEADO y
                //  refresca el feedback: rompe la espiral de estado rancio
                //  (ver TwoWayFailureRecoveryPolicy::evolve_locals_in_hybrid).
                std::vector<SectionResponse> hybrid_responses;
                int hybrid_failed = 0;
                const auto micro_h0 = std::chrono::steady_clock::now();
                solve_locals_once_(macro_solver_->time(),
                                   hybrid_responses,
                                   hybrid_failed);
                const auto micro_h1 = std::chrono::steady_clock::now();
                last_report_.local_seconds +=
                    std::chrono::duration<double>(
                        micro_h1 - micro_h0).count();
                last_responses_ = hybrid_responses;
                if (hybrid_failed == 0) {
                    finalize_local_models_(
                        macro_solver_->time(), &hybrid_responses);
                    for (std::size_t i = 0;
                         i < model_.num_sites(); ++i)
                    {
                        const auto macro_state =
                            model_.bridge().extract(
                                model_.site(i));
                        hybrid_responses[i].strain_ref = macro_state.strain;
                        hybrid_responses[i].site.frame =
                            macro_state.site.frame;
                        regularize_two_way_tangent_(
                            i, hybrid_responses[i], nullptr);
                    }
                    last_converged_responses_ = hybrid_responses;
                    last_report_.feedback =
                        Feedback::current;
                } else {
                    //  Un local falló: su historia no se comitea; se
                    //  restaura el inicio de paso para no dejar estado
                    //  parcial (el feedback conserva el último refresco).
                    for (std::size_t i = 0;
                         i < model_.num_sites(); ++i)
                    {
                        model_.locals()[i].restore_checkpoint(
                            local_checkpoints[i]);
                        model_.locals()[i].set_auto_commit(true);
                    }
                }
            }

            last_report_.converged = true;
            last_report_.rolled_back = true;
            last_report_.hybrid_active = true;
            last_report_.regime =
                Regime::hybrid;
            last_report_.stop_reason =
                StopReason::hybrid_done;
            {
                const char* base_reason =
                    last_report_.num_failed > 0
                        ? "micro_solve_failed_advanced_with_last_feedback"
                        : (staggered_macro_failed
                               ? "staggered_macro_failed_advanced_with_"
                                 "last_feedback"
                               : "max_iterations_advanced_with_last_feedback");
                //  One label per field: the retry with cleared feedback is
                //  kept in hybrid_retried_with_cleared_feedback.
                last_report_.hybrid_reason = base_reason;
                last_report_.hybrid_retried_with_cleared_feedback =
                    used_cleared_feedback;
            }
            last_report_.replay_status =
                "deferred_after_two_way_failure";
            last_report_.force_jump = has_last_feedback
                ? max_force_gap_(current, last_converged_responses_)
                : std::numeric_limits<double>::infinity();
            ++hybrid_window_steps_;
            hybrid_success_steps_ = 0;
            last_report_.hybrid_window_steps = hybrid_window_steps_;
            last_report_.hybrid_success_steps = hybrid_success_steps_;
            last_report_.return_ready = false;
            sync_local_runtime_report_();
            ++analysis_steps_;
            return true;
        };

        if (!accepted) {
            if (try_hybrid_observation_window()) {
                return true;
            }

            macro_solver_->restore(macro_checkpoint);
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                model_.locals()[i].restore_checkpoint(local_checkpoints[i]);
                model_.locals()[i].set_auto_commit(true);
            }
            restore_previous_injection_();
            set_macro_trial_mode_(false);
            last_report_.converged = false;
            last_report_.rolled_back = true;
            last_report_.stop_reason =
                (last_report_.num_failed > 0)
                    ? StopReason::local_failed
                    : (staggered_macro_failed
                           ? StopReason::macro_failed
                           : StopReason::max_iter);
            return false;
        }

        const double accepted_work_gap =
            last_converged_responses_.empty()
                ? 0.0
                : max_force_gap_(current, last_converged_responses_);

        const bool strict_work_gate =
            two_way_failure_recovery_policy_.mode ==
                TwoWayFailureRecoveryMode::StrictTwoWay
            && two_way_failure_recovery_policy_.strict_jump
            && !last_converged_responses_.empty()
            && two_way_failure_recovery_policy_.jump_rtol > 0.0;
        if (strict_work_gate
            && (!std::isfinite(accepted_work_gap)
                || accepted_work_gap >
                    two_way_failure_recovery_policy_.jump_rtol))
        {
            macro_solver_->restore(macro_checkpoint);
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                model_.locals()[i].restore_checkpoint(local_checkpoints[i]);
                model_.locals()[i].set_auto_commit(true);
            }
            restore_previous_injection_();
            set_macro_trial_mode_(false);
            last_report_.converged = false;
            last_report_.rolled_back = true;
            last_report_.stop_reason =
                StopReason::max_iter;
            last_report_.hybrid_reason =
                "strict_two_way_force_jump_rejected";
            last_report_.force_jump = accepted_work_gap;
            last_report_.return_ready = false;
            sync_local_runtime_report_();
            return false;
        }

        for (const auto& response : current) {
            model_.bridge().inject(response);
        }

        macro_solver_->commit();
        finalize_local_models_(macro_solver_->time(), &current);
        sync_local_runtime_report_();
        last_converged_responses_ = current;

        set_macro_trial_mode_(false);
        last_report_.converged = true;
        last_report_.stop_reason = StopReason::converged;
        last_report_.regime = Regime::strict;
        last_report_.feedback = Feedback::current;
        last_report_.hybrid_active = false;
        last_report_.replay_status = "not_needed";
        last_report_.force_jump = accepted_work_gap;
        if (hybrid_window_steps_ > 0) {
            const bool stable_force =
                last_report_.max_force_residual_rel <=
                two_way_failure_recovery_policy_.residual_rtol;
            const bool stable_work =
                last_report_.force_jump <=
                two_way_failure_recovery_policy_.jump_rtol;
            bool finite_tangent = true;
            for (const auto& response : current) {
                finite_tangent =
                    finite_tangent && response.tangent.allFinite();
            }
            if (stable_force && stable_work && finite_tangent) {
                ++hybrid_success_steps_;
            } else {
                hybrid_success_steps_ = 0;
            }
            last_report_.return_ready =
                hybrid_success_steps_ >=
                two_way_failure_recovery_policy_.return_steps;
        } else {
            hybrid_success_steps_ = 0;
            last_report_.return_ready = true;
        }
        last_report_.hybrid_window_steps = hybrid_window_steps_;
        last_report_.hybrid_success_steps = hybrid_success_steps_;
        ++analysis_steps_;
        return true;
    }

public:
    Analysis(
        MacroSolverT& macro_solver,
        ModelT model,
        std::unique_ptr<CouplingAlgorithm> algorithm,
        std::unique_ptr<CouplingConvergence> convergence =
            std::make_unique<Tolerances>(),
        std::unique_ptr<detail::Relaxer> relaxation =
            std::make_unique<NoRelaxation>(),
        ExecutorT executor = {})
        : model_{std::move(model)}
        , macro_solver_{&macro_solver}
        , executor_{std::move(executor)}
        , algorithm_{std::move(algorithm)}
        , convergence_{std::move(convergence)}
        , relaxation_{std::move(relaxation)}
    {
        local_runtime_.resize(model_.num_sites());
    }

    void set_coupling_start_step(int step) { coupling_start_step_ = step; }
    void set_section_dimensions(double w, double h) {
        section_width_ = w;
        section_height_ = h;
    }
    void set_tangent_perturbation(double h) { tangent_perturbation_ = h; }
    void set_local_tangent_computation_mode(TangentMode mode)
    {
        local_tangent_computation_mode_ = mode;
    }
    void set_local_finite_difference_tangent_settings(
        FdTangentOptions settings)
    {
        local_fd_tangent_settings_ = settings;
    }
    void set_macro_failure_backtracking(int attempts, double factor = 0.5)
    {
        macro_failure_backtrack_attempts_ = std::max(0, attempts);
        macro_failure_backtrack_factor_ = std::clamp(factor, 0.0, 1.0);
    }
    void set_macro_step_cutback(int attempts, double factor = 0.5)
    {
        macro_step_cutback_attempts_ = std::max(0, attempts);
        macro_step_cutback_factor_ = std::clamp(factor, 0.0, 1.0);
    }
    void set_one_way_micro_cutback(int attempts,
                                   double factor = 0.5,
                                   double min_increment = 0.0)
    {
        one_way_micro_cutback_attempts_ = std::max(0, attempts);
        one_way_micro_cutback_factor_ = std::clamp(factor, 0.0, 1.0);
        one_way_micro_cutback_min_increment_ = std::max(0.0, min_increment);
    }
    void set_site_adaptive_relaxation(
        AdaptiveRelaxation settings)
    {
        settings.growth_limit =
            std::max(1.0, settings.growth_limit);
        settings.max_cuts =
            std::max(0, settings.max_cuts);
        settings.factor =
            std::clamp(settings.factor, 0.0, 1.0);
        settings.min_alpha = std::clamp(settings.min_alpha, 0.0, 1.0);
        site_adaptive_relaxation_ = settings;
    }
    void set_two_way_tangent_regularization(
        Regularization settings)
    {
        settings.blend_alpha =
            std::clamp(settings.blend_alpha, 0.0, 1.0);
        settings.negative_floor =
            std::max(0.0, settings.negative_floor);
        settings.positive_floor =
            std::max(0.0, settings.positive_floor);
        two_way_tangent_regularization_ = settings;
    }
    void set_two_way_feedback_limiter(
        JumpLimit settings)
    {
        settings.limit = std::max(0.0, settings.limit);
        settings.min_alpha = std::clamp(settings.min_alpha, 0.0, 1.0);
        two_way_feedback_limiter_ = settings;
    }
    void set_two_way_force_feedback_limiter(
        GapLimit settings)
    {
        settings.limit = std::max(0.0, settings.limit);
        settings.min_alpha = std::clamp(settings.min_alpha, 0.0, 1.0);
        settings.enabled = settings.enabled && settings.limit > 0.0;
        two_way_force_feedback_limiter_ = settings;
    }
    void set_two_way_failure_recovery_policy(
        Recovery policy) noexcept
    {
        policy.max_hybrid_steps = std::max(0, policy.max_hybrid_steps);
        policy.return_steps =
            std::max(1, policy.return_steps);
        policy.jump_rtol =
            std::max(0.0, policy.jump_rtol);
        policy.residual_rtol =
            std::max(0.0, policy.residual_rtol);
        two_way_failure_recovery_policy_ = policy;
    }
    [[nodiscard]] const Recovery&
    two_way_failure_recovery_policy() const noexcept
    {
        return two_way_failure_recovery_policy_;
    }
    void set_predictor_admissibility_filter(
        double min_symmetric_eigenvalue,
        int backtrack_attempts,
        double backtrack_factor = 0.5)
    {
        predictor_admissibility_filter_enabled_ = backtrack_attempts > 0;
        predictor_min_symmetric_eigenvalue_ = min_symmetric_eigenvalue;
        predictor_admissibility_backtrack_attempts_ =
            std::max(0, backtrack_attempts);
        predictor_admissibility_backtrack_factor_ =
            std::clamp(backtrack_factor, 0.0, 1.0);
    }
    void set_local_subproblem_runtime_settings(
        RuntimeOptions settings)
    {
        local_runtime_.set_options(std::move(settings));
        local_runtime_.resize(model_.num_sites());
    }
    void set_force_residual_norm(Norm norm) noexcept {
        force_residual_norm_ = norm;
    }
    void set_tangent_residual_norm(Norm norm) noexcept {
        tangent_residual_norm_ = norm;
    }

    [[nodiscard]] Norm force_residual_norm() const noexcept
    {
        return force_residual_norm_;
    }

    [[nodiscard]] Norm tangent_residual_norm()
        const noexcept
    {
        return tangent_residual_norm_;
    }

    [[nodiscard]] ModelT& model() noexcept { return model_; }
    [[nodiscard]] const ModelT& model() const noexcept { return model_; }

    [[nodiscard]] const CouplingReport& report() const noexcept {
        return last_report_;
    }

    [[nodiscard]] const std::vector<SectionResponse>&
    responses() const noexcept {
        return last_responses_;
    }

    [[nodiscard]] int last_staggered_iterations() const noexcept {
        return last_report_.num_iter;
    }

    //  Name of the relaxation policy actually in force, so a campaign log can
    //  record which one ran instead of only its initial factor.
    [[nodiscard]] std::string_view relaxation_name() const noexcept {
        return relaxation_ ? relaxation_->name() : std::string_view{"none"};
    }

    [[nodiscard]] bool last_converged() const noexcept {
        return last_report_.converged;
    }

    [[nodiscard]] std::size_t num_steps() const noexcept {
        return analysis_steps_;
    }

    [[nodiscard]] const detail::Runtime<LocalModelT>&
    local_subproblem_runtime() const noexcept
    {
        return local_runtime_;
    }

    [[nodiscard]] detail::Runtime<LocalModelT>&
    local_subproblem_runtime() noexcept
    {
        return local_runtime_;
    }

    [[nodiscard]] Checkpoint checkpoint() const
    {
        Checkpoint bundle;
        bundle.macro = macro_solver_->checkpoint();
        bundle.locals.reserve(model_.num_sites());
        for (const auto& local_model : model_.locals()) {
            bundle.locals.push_back(
                local_model.capture_checkpoint());
        }
        bundle.responses = last_responses_;
        bundle.accepted = last_converged_responses_;
        bundle.num_steps = analysis_steps_;
        bundle.valid = true;
        return bundle;
    }

    void restore(const Checkpoint& bundle)
    {
        if (!bundle.valid) {
            return;
        }

        macro_solver_->restore(bundle.macro);
        for (std::size_t i = 0;
             i < model_.num_sites() && i < bundle.locals.size();
             ++i)
        {
            model_.locals()[i].restore_checkpoint(
                bundle.locals[i]);
            model_.locals()[i].set_auto_commit(true);
        }

        last_responses_ = bundle.responses;
        last_converged_responses_ = bundle.accepted;
        analysis_steps_ = bundle.num_steps;
        restore_previous_injection_();
        set_macro_trial_mode_(false);
        last_report_ = CouplingReport{};
        initialize_report_norms_(
            last_report_, force_residual_norm_, tangent_residual_norm_);
    }

    bool initialize_local_models(bool seed_predictor = true)
    {
        last_report_ = CouplingReport{};
        initialize_report_norms_(
            last_report_, force_residual_norm_, tangent_residual_norm_);
        last_responses_.clear();
        last_report_.coupling = algorithm_->mode();
        last_report_.num_iter = 0;
        last_report_.stop_reason = StopReason::not_run;

        std::vector<SectionResponse> responses;
        solve_locals_once_(macro_solver_->time(),
                           responses,
                           last_report_.num_failed);

        for (std::size_t i = 0; i < model_.num_sites(); ++i) {
            auto macro_state =
                model_.bridge().extract(model_.site(i));
            responses[i].strain_ref = macro_state.strain;
            responses[i].site.frame = macro_state.site.frame;

            auto& local_model = model_.locals()[i];
            local_model.commit_trial_state();
            local_model.set_auto_commit(true);
            local_runtime_.save_accepted(
                i,
                local_model,
                responses[i],
                macro_state);
        }

        last_report_.converged = (last_report_.num_failed == 0);
        if (!last_report_.converged) {
            last_report_.stop_reason =
                StopReason::init_failed;
        }
        if (seed_predictor && last_report_.converged) {
            last_converged_responses_ = responses;
        }
        last_responses_ = responses;
        sync_local_runtime_report_();
        return last_report_.converged;
    }

    bool step()
    {
        if (!should_couple_this_step_()) {
            return perform_macro_only_step_();
        }

        switch (algorithm_->mode()) {
            case Coupling::one_way:
                return perform_one_way_downscaling_();
            case Coupling::lagged:
                return perform_lagged_feedback_();
            case Coupling::two_way:
                return perform_iterated_two_way_fe2_();
        }

        return false;
    }
};

}  // namespace fall_n::fe2

#endif // FALL_N_SRC_ANALYSIS_MULTISCALE_ANALYSIS_HH
