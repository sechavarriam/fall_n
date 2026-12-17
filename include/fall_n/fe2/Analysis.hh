#pragma once

/// \file
/// fall_n::fe2::Analysis, the driver of a two-scale FE² analysis: a macro beam solver and one
/// local model per coupling site, coupled through homogenized section laws by one-way
/// downscaling, lagged feedback or a two-way staggered fixed point with relaxation, limiters,
/// macro cutback and a fallback regime [FeyelChaboche2000_FE2, KuttlerWall2008_FixedPointFSI,
/// Geers2010_ComputationalHomogenizationTrends]; checkpoints of both scales; a report per step.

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

#include <fall_n/fe2/Relaxation.hh>
#include <fall_n/fe2/TangentOptions.hh>
#include <fall_n/fe2/RuntimeOptions.hh>
#include <fall_n/fe2/Executor.hh>
#include <fall_n/fe2/tangent_floor.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/GapScales.hh>

namespace fall_n::fe2 {

/// Two-scale FE² analysis: a macro beam solver coupled to one local model per coupling site.
///
/// Each local model represents a section integration point (Site) of a macro beam. The macro
/// side drives it with the kinematics of the beam (the two end sections, or a profile of
/// sections) and reads back a SectionResponse: the homogenized resultants
/// f = (N, M_y, M_z, V_y, V_z, T) [F, F·L, F·L, F, F, F·L], the section tangent D = ∂f/∂e and the
/// reference strain e_ref at which f was taken, with e = (ε₀, κ_y, κ_z, γ_y, γ_z, φ')
/// [-, 1/L, 1/L, -, -, 1/L]. The bridge injects it into the macro section as the affine law
///     s(e) = f + D (e − e_ref).
///
/// step() advances one macro step in the mode of the CouplingAlgorithm:
/// - before coupling_start_step, or without sites, the macro solver steps alone;
/// - Coupling::one_way: a macro step with no injected law, then every local model at the macro
///   state reached; nothing returns to the macro model (perform_one_way_downscaling_);
/// - Coupling::lagged: a macro step with the laws of the previous step, then every local model,
///   whose responses become the laws of the next step (perform_lagged_feedback_);
/// - Coupling::two_way: a staggered fixed point between the macro step and the local models,
///   accepted by the CouplingConvergence, with a fallback regime when it fails
///   (perform_iterated_two_way_fe2_).
///
/// Accepted versus converged: CouplingReport::converged and last_converged() are true whenever
/// step() accepted the step and advanced. In the two-way mode a step accepted by the fallback
/// rule (Recovery mode HybridObservationWindow) also reports converged = true, with
/// regime = Regime::hybrid and stop_reason = StopReason::hybrid_done, although the iterates
/// never met the exchange tolerance. Only regime = Regime::strict with
/// stop_reason = StopReason::converged means that the CouplingConvergence accepted the exchange.
/// One-way and lagged steps test no exchange tolerance: converged means that the macro step and
/// every local solve succeeded.
///
/// Threads: the local solves of one pass run through ExecutorT. OpenMPExecutor is rejected at
/// compile time unless thread_safe_local<LocalModelT> is true, because PETSc is not thread safe;
/// local models that build PETSc objects run with SerialExecutor. Another executor type is not
/// checked.
///
/// Failed macro steps: the cutback, backtracking and fallback branches react to a macro step
/// that returns false. DynamicAnalysis throws petsc::Error from a failed step instead while
/// TSSetErrorIfStepFails is on (the PETSc default); the analysis does not catch it.
///
/// Deviation from [FeyelChaboche2000_FE2]: the local model is a domain of the size of the member
/// driven by the kinematics of the beam, not a representative volume driven by the strain of one
/// point, and the two scales are coupled by a staggered fixed point over whole macro steps, not
/// by a local solve inside every macro Newton iteration.
///
/// \tparam MacroSolverT  macro analysis engine; models solve::Checkpointable. The two-way mode
///                       also requires solve::TrialControllable (checked at compile time).
///                       time_step(), set_time_step(), converged_reason(), num_iter(),
///                       residual_norm() and set_observer_notifications() are used when the
///                       engine has them. NonlinearAnalysis and DynamicAnalysis model it.
/// \tparam MacroBridgeT  bridge to the macro model with the members that CoupledModel lists
/// \tparam LocalModelT   local model; models fe2::LocalModel and has a nested checkpoint_type
/// \tparam ExecutorT     executor whose for_each(count, fn) calls fn(i) once for every i in
///                       [0, count); SerialExecutor by default
template <solve::Checkpointable MacroSolverT,
          typename MacroBridgeT,
          LocalModel LocalModelT,
          typename ExecutorT = SerialExecutor>
class Analysis {
    // OpenMPExecutor only with local models declared thread safe (thread_safe_local).
    static_assert(!std::is_same_v<std::remove_cvref_t<ExecutorT>, OpenMPExecutor>
                      || thread_safe_local<std::remove_cvref_t<LocalModelT>>,
                  "OpenMPExecutor runs local models concurrently and PETSc is not thread "
                  "safe: use SerialExecutor, or set thread_safe_local<L> = true for a local "
                  "model that makes no PETSc calls");

    using ModelT = CoupledModel<MacroBridgeT, LocalModelT>;  ///< bridge, sites and local models
    /// Checkpoint of the macro solver.
    using MacroCheckpointT = typename std::remove_cvref_t<MacroSolverT>::checkpoint_type;
    /// Checkpoint of one local model.
    using LocalCheckpointT = typename std::remove_cvref_t<LocalModelT>::checkpoint_type;

public:
    /// Copy of the state of both scales, made by checkpoint() and put back by restore().
    ///
    /// It does not hold the CouplingReport, the step counters of the fallback regime, the
    /// relaxation history and tangent scales of the sites, or the state of the local runtime
    /// (activation and seed checkpoints); restore() leaves those as they are.
    struct Checkpoint {
        MacroCheckpointT macro{};                  ///< checkpoint of the macro solver
        std::vector<LocalCheckpointT> locals{};    ///< checkpoint of every local model, site order
        std::vector<SectionResponse> responses{};  ///< responses of the last local solve
        /// Responses held as the last accepted feedback: the predictor of the next two-way step,
        /// the reference of the jump limiter and the laws that restore() injects.
        std::vector<SectionResponse> accepted{};
        std::size_t num_steps{0};  ///< accepted steps, num_steps() [-]
        bool valid{false};         ///< true when made by checkpoint(); restore() ignores false
    };

private:
    ModelT model_;                          ///< bridge, sites and local models, owned
    MacroSolverT* macro_solver_{nullptr};   ///< macro solver, not owned; outlives the analysis
    ExecutorT executor_{};                  ///< executor of the per-site local solves

    /// Coupling mode and iteration budget, owned; not null (not checked).
    std::unique_ptr<CouplingAlgorithm>   algorithm_;
    /// Acceptance test of a two-way iterate, owned; not null (not checked).
    std::unique_ptr<CouplingConvergence> convergence_;
    /// Relaxation prototype, owned; every site relaxes with its own clone (site_relaxations_).
    std::unique_ptr<detail::Relaxer>    relaxation_;
    /// One relaxation instance per coupling site, cloned from relaxation_ at first use. A
    /// stateful policy (Aitken) then keeps the history of each site apart from the others; a
    /// stateless one gives the same result as a single shared instance.
    mutable std::vector<std::unique_ptr<detail::Relaxer>> site_relaxations_{};

    /// Relaxation instance of site `site`, cloned from relaxation_ at its first use.
    ///
    /// \param site  index of the site [-]
    /// \pre relaxation_ is not null (not checked)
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

    /// 1-based index of the first coupled step [-]; earlier steps run the macro solver alone.
    int    coupling_start_step_{0};
    /// Width of the macro section [L]: it sets the scales of the residual norms (make_scales)
    /// and goes to LocalModel::response.
    double section_width_{0.30};
    /// Height of the macro section [L], with the same two uses as section_width_.
    double section_height_{0.30};
    /// Perturbation of the generalized strain that LocalModel::response uses for
    /// finite-difference tangents [units of e].
    double tangent_perturbation_{1.0e-6};
    /// Tangent mode requested from every local model that has set_tangent_mode.
    TangentMode local_tangent_computation_mode_{
        TangentMode::condensed};
    /// Finite-difference settings handed to every local model that has set_fd_tangent.
    FdTangentOptions
        local_fd_tangent_settings_{};
    /// Norm of the force residual between macro section forces and local resultants.
    Norm force_residual_norm_{
        Norm::state_weighted};
    /// Norm of the tangent residual between two successive section tangents.
    Norm tangent_residual_norm_{
        Norm::state_weighted};
    /// True when the predictor filter runs (apply_predictor_admissibility_filter_).
    bool predictor_admissibility_filter_enabled_{false};
    /// Lower bound on the smallest eigenvalue of the symmetric part of a predicted tangent
    /// [units of D].
    double predictor_min_symmetric_eigenvalue_{0.0};
    int predictor_admissibility_backtrack_attempts_{0};     ///< blends tried by the filter [-]
    double predictor_admissibility_backtrack_factor_{0.5};  ///< attempt k blends with factorᵏ [-]
    int macro_step_cutback_attempts_{0};     ///< shorter macro increments tried per solve [-]
    double macro_step_cutback_factor_{0.5};  ///< attempt k uses the increment times factorᵏ [-]
    /// Retries of a one-way step after a local failure, each with a shorter macro increment [-].
    int one_way_micro_cutback_attempts_{0};
    double one_way_micro_cutback_factor_{0.5};  ///< retry k uses the increment times factorᵏ [-]
    /// Smallest increment of a one-way retry [T or -]; 0 sets no bound.
    double one_way_micro_cutback_min_increment_{0.0};
    /// Blends of the predictor toward the baseline tried after a failed two-way macro solve [-].
    int macro_failure_backtrack_attempts_{0};
    double macro_failure_backtrack_factor_{0.5};  ///< attempt k blends with α = factorᵏ [-]
    AdaptiveRelaxation site_adaptive_relaxation_{};  ///< per-site adaptive relaxation, two-way
    Regularization two_way_tangent_regularization_{};  ///< regularization of two-way tangents
    JumpLimit two_way_feedback_limiter_{};  ///< limit on the jump from the accepted feedback
    GapLimit two_way_force_feedback_limiter_{};  ///< limit on the gap to the macro forces
    Recovery two_way_failure_recovery_policy_{};  ///< regime of a two-way step that fails
    /// Steps accepted in the hybrid regime since construction [-]; never reset, not by
    /// restore() either.
    int hybrid_window_steps_{0};
    /// Consecutive strict steps after a hybrid step that passed the return test [-].
    int hybrid_success_steps_{0};
    std::size_t analysis_steps_{0};  ///< accepted steps [-]

    /// Report of the last step(), initialize_local_models() or restore().
    CouplingReport last_report_{};
    /// Responses of the last local solve, accepted or not, in site order.
    std::vector<SectionResponse> last_responses_{};
    /// Feedback held for the next step, in site order: written by initialize_local_models (with
    /// seed_predictor and no failure), by every lagged step (failed responses included), by an
    /// accepted strict two-way step, and by a hybrid step whose evolve_locals solve succeeded at
    /// every site. In the last case it holds responses that never met the exchange tolerance.
    std::vector<SectionResponse> last_converged_responses_{};
    /// Reference stiffness of the components of the section tangent of each site, taken at the
    /// first regularization of that site (strain_scale); it makes the tangent floors independent
    /// of the unit system. Kept across restores of the same analysis object.
    std::vector<std::optional<StrainScale>> tangent_scales_{};
    /// Per-site runtime services: adaptive activation, seed checkpoints, solve counts and timings.
    detail::Runtime<LocalModelT> local_runtime_{};

    /// Relative force jump between two responses, ‖f_a − f_b‖ / max(1, ‖f_a‖, ‖f_b‖) [-].
    ///
    /// The Euclidean norm runs unscaled over components of mixed units (forces and moments).
    [[nodiscard]] static double force_gap_(
        const SectionResponse& a,
        const SectionResponse& b)
    {
        const double denom =
            std::max({1.0, a.forces.norm(), b.forces.norm()});
        return (a.forces - b.forces).norm() / denom;
    }

    /// Smallest and largest eigenvalue of the symmetric part (D + Dᵀ)/2 of a section tangent
    /// [units of D]; (0, 0) when the eigensolver fails.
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

    /// Stiffness scale d of site `site` (strain_scale): set at its first call from the diagonal
    /// of the reference tangent when there is one, else of the response, and kept afterwards.
    ///
    /// \param site       index of the site [-]
    /// \param response   iterate of the site
    /// \param reference  predictor of the site, or null
    /// \return d_j = |D_jj|, or 1 where D_jj is zero or not finite [units of D]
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

    /// Regularizes the section tangent D of a two-way iterate in the mode set by
    /// set_two_way_tangent_regularization; the resultants are kept.
    ///
    /// - blend and blend_spectral, with a reference D_P: D ← α D + (1 − α) D_P, α = blend_alpha;
    /// - spectral_floor and blend_spectral: D ← floor_spectrum(D, d, negative_floor,
    ///   positive_floor), with d the stiffness scale of the site (tangent_scale_);
    /// - secant_column: every column j that is marked invalid, is not finite or has
    ///   |D_jj| < max(positive_floor · d_j, 10⁻¹²) becomes a diagonal column whose entry is the
    ///   largest of that threshold, |D_jj| before regularization, |D_P,jj| and the secant
    ///   |f_j / e_ref,j| (when |e_ref,j| > 10⁻¹⁴); the column is then marked valid and not
    ///   central.
    /// When D changed, the response is marked regularized and not consistent, the correction
    /// is recorded with the relative change ‖ΔD‖ / max(1, ‖D‖), and the extreme eigenvalues of
    /// the symmetric part before and after are stored.
    ///
    /// \param site       index of the site [-]
    /// \param response   iterate whose tangent is regularized, with e_ref already set
    /// \param reference  predictor of the site, or null when there is none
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
            // Each component is compared with a fraction of its own reference stiffness,
            // never with a scale built from the other components.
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

    /// Jump limiter: pulls a two-way iterate R toward the last accepted feedback A of its site
    /// when their relative force jump exceeds the limit.
    ///
    /// With JumpLimit enabled, a reference and limit > 0: if g = force_gap_(R, A) > limit, R
    /// becomes α R + (1 − α) A (detail::blend, resultants and tangent) with
    /// α = clamp(limit / g, min_alpha, 1), marked not consistent with the correction
    /// jump_limiter. With min_alpha > limit / g the jump stays above the limit.
    ///
    /// \param response            iterate R, changed in place
    /// \param accepted_reference  last accepted feedback of the site, or null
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

    /// Gap limiter: pulls the resultants f of a two-way iterate toward the macro section forces
    /// f_mac of its site when their scaled gap exceeds the limit; the tangent is kept.
    ///
    /// With GapLimit enabled and limit > 0, g is the larger of the force residual and the
    /// largest component residual (force_residual_metric_ with the scales W of the force norm).
    /// If g > limit: f ← f_mac + α (f − f_mac) with α = clamp(limit / g, min_alpha, 1), then every
    /// component with |W_i (f_i − f_mac,i)| > limit · max(1, |W_i f_mac,i|) is clipped to that
    /// bound. Every component residual is then at most the limit, whatever the local model
    /// returned (unless min_alpha = 1, which leaves f as it is). The response is marked
    /// regularized and not consistent, with the correction gap_limiter.
    ///
    /// \param response     iterate, changed in place
    /// \param macro_state  macro state of the site, solved with the predictor injected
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
        const auto metrics = measure_gap(
            macro_state.forces, response.forces, scales);
        const double gap =
            std::max(metrics.gap, metrics.max_gap);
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

    /// Scales of `norm` for the section of this analysis at a macro state: make_scales with the
    /// section width and height, the macro strain and the macro forces.
    [[nodiscard]] GapScales residual_scales_(
        Norm norm,
        const SectionState& macro_state) const
    {
        return make_scales(
            norm,
            section_width_,
            section_height_,
            macro_state.strain,
            macro_state.forces);
    }

    /// Writes the two residual norms into `report` and sets its per-step fields of the attempted
    /// macro state, relaxation, predictor filter, regime, feedback and cutbacks to their initial
    /// values.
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

    /// Copies the converged reason, the iteration count and the residual norm of the last macro
    /// solve into the report, each one when the macro solver has it.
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

    /// Records in the report the time and the step number that the macro solver reached in the
    /// step being attempted; they stay in the report when the step is later undone.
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

    /// Force residual between the macro section forces f_mac and the local resultants f,
    ///     r_f = ‖W (f_mac − f)‖ / max(1, ‖W f_mac‖, ‖W f‖)   [-],
    /// with W the diagonal scales of the force norm at the macro state (residual_scales_).
    ///
    /// \param macro_state        macro state of the site
    /// \param response           local response of the site
    /// \param component_scales   receives the diagonal of W when not null
    /// \param max_component_gap  receives max_i |W_i (f_mac,i − f_i)| / max(1, |W_i f_mac,i|,
    ///                           |W_i f_i|) [-] when not null
    /// \return r_f
    [[nodiscard]] double force_residual_metric_(
        const SectionState& macro_state,
        const SectionResponse& response,
        std::array<double, 6>* component_scales = nullptr,
        double* max_component_gap = nullptr) const
    {
        const auto scales = residual_scales_(force_residual_norm_, macro_state);
        const auto metrics = measure_gap(
            macro_state.forces, response.forces, scales);
        if (component_scales) {
            *component_scales = metrics.component_scales;
        }
        if (max_component_gap) {
            *max_component_gap = metrics.max_gap;
        }
        return metrics.gap;
    }

    /// Tangent residual between two section tangents,
    ///     r_D = ‖D̃ − D̃_prev‖_F / max(1, ‖D̃‖_F, ‖D̃_prev‖_F)   [-],
    /// with D̃_ij = r_i D_ij c_j and r, c the row and column scales of the tangent norm at the
    /// macro state (residual_scales_).
    ///
    /// \param macro_state     macro state of the site
    /// \param current         response with the tangent D
    /// \param previous        response with the tangent D_prev
    /// \param row_scales      receives r when not null
    /// \param column_scales   receives c when not null
    /// \param max_column_gap  receives the largest relative gap of one column of D̃ [-] when not
    ///                        null
    /// \return r_D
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
        const auto metrics = measure_gap(
            current.tangent, previous.tangent, scales);
        if (row_scales) {
            *row_scales = metrics.row_scales;
        }
        if (column_scales) {
            *column_scales = metrics.column_scales;
        }
        if (max_column_gap) {
            *max_column_gap = metrics.max_gap;
        }
        return metrics.gap;
    }

    /// True for not_ready, solve_failed and invalid_operator; a degraded response is usable.
    [[nodiscard]] static bool is_hard_failure_(ResponseStatus status)
    {
        return status == ResponseStatus::not_ready
            || status == ResponseStatus::solve_failed
            || status == ResponseStatus::invalid_operator;
    }

    /// Adds one response to the failure count and list and to the regularization count of
    /// `report`.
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

    /// Largest relative force jump force_gap_ over the sites of two response sets [-]; +∞ when
    /// the sets differ in length. CouplingReport::force_jump and Recovery::jump_rtol use it.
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

    /// True when the smallest eigenvalue of the symmetric part of the predicted tangent is at
    /// least predictor_min_symmetric_eigenvalue_.
    [[nodiscard]] bool is_predictor_response_admissible_(
        const SectionResponse& response) const
    {
        return response.tangent_min_symmetric_eigenvalue
            >= predictor_min_symmetric_eigenvalue_;
    }

    /// True when every predicted response is admissible (is_predictor_response_admissible_).
    ///
    /// \param responses           predicted responses
    /// \param inadmissible_sites  when not null, cleared and filled with the sites that fail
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

    /// Baseline toward which the predictor filter blends.
    ///
    /// \param predictor  predicted responses
    /// \param baseline   preferred baseline, the last predictor with which the macro solve
    ///                   succeeded in this step
    /// \return `baseline` when it has one response per site; otherwise the predictor with zero
    ///         resultants and tangent, marked consistent; empty when the predictor does not have
    ///         one response per site either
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

    /// Predictor filter: when some predicted tangent has a symmetric part whose smallest
    /// eigenvalue is below predictor_min_symmetric_eigenvalue_, blends the whole predictor
    /// toward the baseline.
    ///
    /// Attempt k = 1, …, attempts replaces every predicted response P_i by α P_i + (1 − α) B_i
    /// (detail::blend) with α = factorᵏ, and stops at the first admissible set. When no attempt
    /// is admissible the predictor keeps the blend of the last attempt and the report marks the
    /// filter unsatisfied; without a baseline for every site the predictor is left as it is and
    /// marked the same way. Blending toward the zero baseline scales the tangent by α, so it can
    /// reach admissibility only for a negative bound. The filter does nothing when it is off or
    /// the predictor does not have one response per site. The report lists the sites found
    /// inadmissible before filtering.
    ///
    /// \param predictor  predicted responses, changed in place
    /// \param baseline   baseline B from predictor_admissibility_baseline_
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

    /// Trial mode of the macro solver. With `enabled`, accepted macro steps stay trial states
    /// (set_commit_rule(false)) and the observers of the solver are not notified; without, the
    /// solver commits and notifies. Each part applies only when the solver has the member.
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

    /// Injects the last accepted feedback at every site, or clears the law of every site when
    /// that feedback does not have one response per site.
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

    /// True when there are sites and the step about to run, number num_steps() + 1, is at or
    /// after coupling_start_step_.
    [[nodiscard]] bool should_couple_this_step_() const
    {
        return model_.num_sites() > 0
            && static_cast<int>(analysis_steps_) + 1 >= coupling_start_step_;
    }

    /// Copies the counters and timings of the local runtime into the report.
    void sync_local_runtime_report_()
    {
        local_runtime_.populate_report(last_report_);
    }

    /// Closes the step of every local model: commits its trial state, turns auto-commit on and
    /// calls finish_step(time).
    ///
    /// \param time                macro time or control parameter of the step [T or -]
    /// \param accepted_responses  when not null, response i and the checkpoint of local model i
    ///                            are also stored in the local runtime as the accepted response
    ///                            and seed of site i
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
            local_model.finish_step(time);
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

    /// Injects `responses` when there is one per site; otherwise clears the law of every site.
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

    /// Passes the tangent mode and the finite-difference settings to a local model, each one
    /// when the local model has set_tangent_mode or set_fd_tangent.
    void configure_local_tangent_policy_(LocalModelT& local_model) const
    {
        if constexpr (requires(LocalModelT& lm, TangentMode mode) {
                          lm.set_tangent_mode(mode);
                      }) {
            local_model.set_tangent_mode(
                local_tangent_computation_mode_);
        }
        if constexpr (requires(
                          LocalModelT& lm,
                          FdTangentOptions settings) {
                          lm.set_fd_tangent(settings);
                      }) {
            local_model.set_fd_tangent(
                local_fd_tangent_settings_);
        }
    }

    /// Drives a local model with the kinematics of the macro beam of its site.
    ///
    /// By default the local model receives the two end sections of the beam
    /// (bridge.extract_ends, then drive(face_a, face_b)). When the local model has has_layers(),
    /// stations() and drive_profile(), the bridge has extract_profile(), and has_layers() returns
    /// true, it receives instead the section kinematics at every station ξ of stations(), which
    /// impose interior section planes of the local domain. Both capabilities are detected at
    /// compile time; without them only the two end sections are passed.
    ///
    /// \param local_model  local model of the site
    /// \param site_index   index of the site [-]
    void update_local_model_kinematics_(LocalModelT& local_model,
                                        std::size_t site_index)
    {
        const auto element_id = model_.site(site_index).element_id;

        if constexpr (
            requires(LocalModelT& lm,
                     std::span<const SectionKinematics> kins) {
                { lm.has_layers() }
                    -> std::convertible_to<bool>;
                { lm.stations() }
                    -> std::convertible_to<std::vector<double>>;
                lm.drive_profile(kins);
            }
            && requires(MacroBridgeT& bridge,
                        std::span<const double> stations) {
                { bridge.extract_profile(
                      std::size_t{}, stations) }
                    -> std::convertible_to<std::vector<SectionKinematics>>;
            })
        {
            if (local_model.has_layers()) {
                const auto stations = local_model.stations();
                const auto kins =
                    model_.bridge().extract_profile(
                        element_id, std::span<const double>{stations});
                local_model.drive_profile(
                    std::span<const SectionKinematics>{kins});
                return;
            }
        }

        const auto ek =
            model_.bridge().extract_ends(element_id);
        local_model.drive(ek.face_a, ek.face_b);
    }

    /// True when the macro solver has the step-size interface: time_step() convertible to double
    /// and set_time_step(double). Static and dynamic macro solvers share it: NonlinearAnalysis
    /// reads and sets the increment Δp of the control parameter [-], DynamicAnalysis the time
    /// step Δt [T].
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

    /// Same test as macro_solver_supports_increment_control_: the step-size interface is one
    /// for static and dynamic macro solvers.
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

    /// Increment of the next macro step, time_step() [T or -], or 0 when the macro solver has no
    /// time_step(). The two constexpr branches test the same expression, so the second is never
    /// taken.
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

    /// Sets the increment of the next macro step through set_time_step when increment > 0 and the
    /// solver has set_time_step; otherwise does nothing. The two constexpr branches test the same
    /// expression, so the second is never taken. The value stays set for the steps that follow.
    ///
    /// \param increment  increment Δp [-] or time step Δt [T]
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

    /// True when the one-way retries can shorten the macro step: the macro solver has the
    /// step-size interface.
    [[nodiscard]] bool macro_solver_supports_one_way_cutback_() const
    {
        return macro_solver_supports_time_step_control_()
            || macro_solver_supports_increment_control_();
    }

    /// Solves every local model once at the current macro state, through the executor.
    ///
    /// For each site it reads the macro state of the site. When the local runtime deactivates
    /// the site, the response is its inactive response (the last accepted one, or a zero law
    /// marked degraded). Otherwise it restores the accepted seed checkpoint of the site when the
    /// runtime keeps one, turns auto-commit on, passes the tangent settings, the kinematics of
    /// the beam and (when the local model has set_macro_state) the macro state, calls
    /// solve_step(time) and takes response(width, height, h). A solve whose result reports
    /// converged = false, or that throws, gives a response marked ResponseStatus::solve_failed;
    /// the message of an exception goes to CouplingReport::failure_messages. e_ref and the frame
    /// of the responses are left to the caller. The report counts of failures and
    /// regularizations are reset and recounted from these responses.
    ///
    /// The seed restore updates a counter shared by all sites of the local runtime without
    /// synchronization, so with seed reuse on this pass is not safe under a concurrent executor.
    ///
    /// \param time              macro time or control parameter of the solve [T or -]
    /// \param responses         resized to one response per site, in site order
    /// \param failed_submodels  set to the number of hard failures (is_hard_failure_) [-]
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
                                  lm.set_macro_state(state);
                              }) {
                    local_model.set_macro_state(macro_state);
                }

                const auto solve_t0 = std::chrono::steady_clock::now();
                auto result = local_model.solve_step(time);
                const auto solve_t1 = std::chrono::steady_clock::now();
                response = local_model.response(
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

    /// Macro step without local solves, for the steps before coupling_start_step and for a
    /// model without sites.
    ///
    /// With the trial mode off the macro solver commits the step; the laws held at the sites
    /// stay injected. The report has stop_reason uncoupled, or macro_failed when the step fails.
    ///
    /// \return true when the macro step succeeded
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

    /// One-way step: a macro step with no law injected, then every local model at the macro
    /// state reached; nothing returns to the macro model.
    ///
    /// It stores checkpoints of the macro solver and of every local model, clears the law of
    /// every site and takes one macro step (step(), trial mode off). If the macro step fails, it
    /// returns false with stop_reason macro_failed. Otherwise it solves every local model
    /// (solve_locals_once_); when none fails, it closes their step (finalize_local_models_, with
    /// the responses stored as accepted seeds) and returns true.
    ///
    /// Retries after a local failure, when the macro solver has the step-size interface and an
    /// increment Δ₀ > 0: attempt k = 1, …, set_one_way_micro_cutback attempts restores both
    /// scales from the stored checkpoints and takes one macro step of
    /// Δ_k = max(Δ_min, Δ₀ · factorᵏ), so a recovered step ends at t₀ + Δ_k, short of t₀ + Δ₀;
    /// Δ_k stays set in the macro solver for the steps that follow. The retries stop early when
    /// Δ_k is not below the restored increment, when a failure happened at Δ_min, or when
    /// factor is 0.
    ///
    /// When the attempts end on a local failure it returns false with stop_reason local_failed:
    /// the local models are back at their stored checkpoints, but the macro solver is not
    /// restored after the last failed attempt and rolled_back stays false. A failed macro step in
    /// a retry restores both scales and sets rolled_back.
    ///
    /// \return true when the step was accepted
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
            local_step_checkpoints.push_back(local_model.checkpoint());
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
                model_.locals()[i].restore(
                    local_step_checkpoints[i]);
                model_.locals()[i].set_auto_commit(true);
            }
            set_macro_trial_mode_(false);
            inject_or_clear_({});
        };

        double requested_increment = nominal_increment;
        bool attempted_micro_failure = false;
        int failed_submodels_before_retry = 0;

        // Attempt 0 takes the increment set in the macro solver; attempt k > 0 starts again
        // from the stored checkpoints with the increment shortened by factor^k.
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
                model_.locals()[i].restore(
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

    /// Lagged step: a macro step with the laws injected at the end of the previous step, then
    /// every local model at the macro state reached; their responses become the laws of the next
    /// step.
    ///
    /// The macro step (step(), trial mode off) uses the law each site holds. If it fails, the
    /// step returns false with stop_reason macro_failed and nothing is undone. Otherwise every
    /// local model is solved (solve_locals_once_), and for each site e_ref is set to the macro
    /// strain, the response is injected and the force residual between the macro section forces
    /// and the local resultants is recorded (force_residual_metric_); no tangent residual is
    /// computed and no exchange tolerance is checked. The local models then close their step,
    /// the responses become the accepted feedback, and converged is true when no local model
    /// failed.
    ///
    /// A failed local response is injected, committed and stored as accepted feedback like the
    /// others: the step returns false and num_steps() does not grow, but the macro step and the
    /// local commits stay.
    ///
    /// \return true when the macro step and every local solve succeeded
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

    /// Two-way step: a staggered fixed point between the macro step and the local models, with a
    /// fallback regime when it fails [FeyelChaboche2000_FE2, KuttlerWall2008_FixedPointFSI].
    ///
    /// With Recovery mode OneWayOnly the step is a one-way step (perform_one_way_downscaling_,
    /// reported with coupling one_way) with replay_status "one_way_only_completed" or
    /// "one_way_only_failed".
    ///
    /// Otherwise it stores checkpoints of the macro solver and of every local model (auto-commit
    /// off), reads the increment Δ₀ = time_step() when the macro solver has it, fixes the target
    /// t₁ = t₀ + Δ₀ (t₁ = t₀ without a positive Δ₀), turns the trial mode of the macro solver on
    /// and runs iterations k = 0, 1, … up to max(2, CouplingAlgorithm::max_iterations()). The
    /// predictor P of iteration 0 is the last accepted feedback (none for the first step unless
    /// initialize_local_models seeded it); that of iteration k > 0 is the iterate R of
    /// iteration k − 1. One iteration:
    /// 1. Predictor filter (apply_predictor_admissibility_filter_).
    /// 2. Macro solve from the stored checkpoint with P injected (try_macro_step). With the
    ///    step-size interface and t₁ > t₀ it sets time_step(Δ) and calls step_to(t₁), which
    ///    succeeds when the verdict is not StepVerdict::stop and time() ≥ t₁ − 10⁻¹² (a pause
    ///    before t₁ counts as a failure); otherwise it calls step(). NonlinearAnalysis (Δ = Δp)
    ///    and DynamicAnalysis (Δ = Δt) take the same branch.
    /// 3. Macro cutback, after a failed solve: Δ · factorᵏ for k = 1, …, set_macro_step_cutback
    ///    attempts, from the increment Δ of this iteration, each a step_to(t₁) in shorter steps
    ///    to the same target. The first success keeps its increment for the later iterations.
    /// 4. Macro backtracking, when the solve still fails: for k = 1, …,
    ///    set_macro_failure_backtracking attempts, P becomes α P₀ + (1 − α) B (detail::blend),
    ///    with P₀ the predictor before the filter, α = factorᵏ and B the last predictor with which
    ///    the macro solve succeeded in this step (the last accepted feedback at first, a zero law
    ///    when there is none for every site), and steps 2 and 3 run again. When the macro solve
    ///    still fails the iterations end (staggered macro failure).
    /// 5. Local solves through the executor: each local model restored to its stored checkpoint,
    ///    driven by the macro kinematics and solved at the macro time (a site that the local
    ///    runtime deactivates gets its inactive response instead); a failure or an exception
    ///    marks the response solve_failed (without a message).
    /// 6. Per site, in order: e_ref ← macro strain; relaxation R ← relax(R, P) by the Relaxer of
    ///    the site (against a zero law when there is no predictor); adaptive relaxation; tangent
    ///    regularization (regularize_two_way_tangent_); jump limiter
    ///    (limit_two_way_feedback_gap_); gap limiter (limit_two_way_force_gap_to_macro_); force
    ///    and tangent residuals of R; diagnostics and a SiteRecord.
    /// 7. When a local model failed the iterations end. Otherwise R becomes the next predictor,
    ///    and the iterate is accepted when CouplingConvergence::is_converged(report) is true.
    ///
    /// The residuals of step 6 compare the final iterate R with the macro state solved with P:
    ///     r_f = ‖W (f_mac − f_R)‖ / max(1, ‖W f_mac‖, ‖W f_R‖),
    ///     r_D = ‖D̃_R − D̃_P‖_F / max(1, ‖D̃_R‖_F, ‖D̃_P‖_F)
    /// (force_residual_metric_, tangent_residual_metric_). They are measured after relaxation and
    /// limiters. With a relaxation factor ω < 1, R − P is ω times the update of the local models,
    /// so r_f measures about ω times the defect of the unrelaxed fixed point. The gap limiter
    /// clips f_R toward f_mac, so every component residual is at most its limit whatever the
    /// local models returned. Without a predictor r_D is 0, and only the force residuals are
    /// tested in iteration 0.
    ///
    /// Strict regime. With Recovery mode StrictTwoWay and strict_jump set, an accepted iterate
    /// whose largest relative force jump from the last accepted feedback (max_force_gap_) exceeds
    /// jump_rtol is rejected: both scales are restored and the report has converged = false,
    /// rolled_back = true, stop_reason max_iter and hybrid_reason
    /// "strict_two_way_force_jump_rejected". Otherwise R is injected for the next step, the macro
    /// solver commits the state it solved with P, the local models close their step, R becomes
    /// the accepted feedback, and the report has converged = true, regime strict, stop_reason
    /// converged, feedback current, replay_status "not_needed" and
    /// force_jump = max_force_gap_(R, previous feedback). return_ready is true before any hybrid
    /// step; after one, it is true once return_steps consecutive strict steps had
    /// max_force_residual_rel ≤ residual_rtol, force_jump ≤ jump_rtol and finite tangents.
    /// Nothing in this class acts on it.
    ///
    /// Hybrid regime, when no iterate was accepted, with Recovery mode HybridObservationWindow and
    /// fewer than max_hybrid_steps hybrid steps since construction (0 sets no bound): both
    /// scales return to the step start and the macro step is taken once more with the last
    /// accepted feedback injected (every law cleared when there is none), with the increment of
    /// the last iteration and without cutback or backtracking. If that fails, clear_on_failure is
    /// set and feedback was injected, it is retried once with every law cleared. On success the
    /// macro solver commits. With evolve_locals the local models are solved at the committed state
    /// (solve_locals_once_) and, when none fails, committed, and their regularized responses
    /// become the accepted feedback; when one fails they return to the step start. Without
    /// evolve_locals the local models keep their state of the step start. The step is accepted
    /// with converged = true, rolled_back = true, regime hybrid, stop_reason hybrid_done and
    /// replay_status "deferred_after_two_way_failure", although no iterate met the exchange
    /// tolerance. hybrid_reason is "micro_solve_failed_advanced_with_last_feedback" when
    /// CouplingReport::num_failed > 0 (the count of the evolve_locals solve when it ran, of the
    /// last iteration otherwise), else "staggered_macro_failed_advanced_with_last_feedback" after
    /// a staggered macro failure, else "max_iterations_advanced_with_last_feedback". The labels
    /// say last_feedback also when the laws were cleared. feedback is last_accepted or cleared
    /// for the law of the macro step, or current once evolve_locals refreshed the feedback;
    /// hybrid_retried_with_cleared_feedback records the retry. force_jump =
    /// max_force_gap_(last iterate, accepted feedback), +∞ without feedback.
    ///
    /// Rejection, when neither regime accepts: both scales are restored, the last accepted
    /// feedback is injected again, and the report has converged = false, rolled_back = true and
    /// stop_reason local_failed, macro_failed or max_iter.
    ///
    /// \return true when the step was accepted, in the strict or in the hybrid regime
    /// \throws whatever the macro solver or the bridge throws outside the local solves; the two
    ///         scales are then left in the middle of the step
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
            local_checkpoints.push_back(local_model.checkpoint());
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
            // One macro solve from the stored checkpoint with `candidate` injected: step_to(t₁)
            // in steps of `requested_increment` with the step-size interface, else one step().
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
            // Macro solve with cutback: after a failure, increment · factor^k toward the same
            // target; a success keeps the shorter increment for the later iterations.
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

            // Baseline of the backtracking: the last predictor with which the macro solve
            // succeeded in this step, or a zero law when it does not cover every site.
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
                // A staggered macro failure ends the iterations without returning: it goes to
                // the same recovery as a loop that does not converge (the hybrid regime, with the
                // last accepted feedback and, when the policy allows, with every law cleared).
                // At a load reversal the affine law frozen at the peak can make the macro solve
                // fail for every increment, and that recovery is then the only way forward.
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
                    local_model.restore(local_checkpoints[i]);
                    configure_local_tangent_policy_(local_model);

                    update_local_model_kinematics_(local_model, i);
                    if constexpr (requires(LocalModelT& lm,
                                            const SectionState& state) {
                                      lm.set_macro_state(state);
                                  }) {
                        local_model.set_macro_state(macro_state);
                    }

                    const auto solve_t0 = std::chrono::steady_clock::now();
                    auto result =
                        local_model.solve_step(macro_solver_->time());
                    const auto solve_t1 = std::chrono::steady_clock::now();
                    current[i] = local_model.response(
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

                // Relaxation R ← relax(R, P). The Relaxer receives the 0-based iteration index;
                // Aitken restarts from its initial factor for the indices 0 and 1.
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
                    // Without a predictor, relax against a zero law (R = ω U for consistent
                    // responses). Otherwise the first macro re-solve would receive the full local
                    // response at once, before the relaxation can act.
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

                // Adaptive relaxation, when the force residual of the site grew beyond
                // growth_limit times that of the previous iteration: blend toward P with
                // α = max(min_alpha, factor^k) and keep the attempt with the smallest residual.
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

                // Regularization and limiters; the residuals are then measured again on the
                // final iterate, which is what the convergence test reads.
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

        // Hybrid regime (Recovery mode HybridObservationWindow): advance the macro step with the
        // last accepted feedback, accept it without an exchange that met the tolerance, and
        // report it as such. Returns false when the regime is off, exhausted or its macro step
        // fails; see the function comment.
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
                model_.locals()[i].restore(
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

            // One macro solve to t₁ with the increment of the last iteration, without cutback or
            // backtracking.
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
                // Last resort: retry the step with every law cleared, so the sites use the macro
                // section law alone. Typical at a load reversal, where the refreshed condensed
                // tangent of a heavily cracked local model is too degraded for the macro Newton
                // solve. Reported as Feedback::cleared; with evolve_locals the local models
                // still advance below, so the coupling can resume at the next step.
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
                // Advance the local models under the committed macro state and refresh the
                // feedback from them (Recovery::evolve_locals), so that the local state does not
                // stay at the last strict step through a run of hybrid steps. This solve resets
                // and recounts CouplingReport::num_failed.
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
                    // A local model failed: no local history is committed, every local model
                    // returns to the step start, and the feedback keeps its last value.
                    for (std::size_t i = 0;
                         i < model_.num_sites(); ++i)
                    {
                        model_.locals()[i].restore(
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
                // One label per field: the retry with cleared feedback is kept in
                // hybrid_retried_with_cleared_feedback. num_failed counts the evolve_locals
                // solve when it ran, else the last iteration.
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

            // Rejection: both scales back to the step start, the last accepted feedback
            // injected again.
            macro_solver_->restore(macro_checkpoint);
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                model_.locals()[i].restore(local_checkpoints[i]);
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

        // Largest relative force jump of the accepted iterate from the last accepted feedback
        // (a force measure, not a work), and the strict jump gate on it (Recovery::strict_jump).
        // A rejection by the gate reports stop_reason max_iter.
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
                model_.locals()[i].restore(local_checkpoints[i]);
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

        // Strict acceptance: the iterate becomes the law of the next step; the macro solver
        // commits the state it solved with the predictor.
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
        // Return test after hybrid steps. return_ready is reported only; this class does not
        // change regime on it.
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
    /// Analysis of `model` driven by `macro_solver`.
    ///
    /// \param macro_solver  macro analysis engine, not owned; it must outlive the analysis
    ///                      (not checked)
    /// \param model         bridge, sites and local models, moved in
    /// \param algorithm     coupling mode and iteration budget, owned; not null (not checked)
    /// \param convergence   acceptance test of a two-way iterate, owned; Tolerances with 0.05
    ///                      on every residual when omitted; not null (not checked)
    /// \param relaxation    relaxation prototype, owned and cloned once per site; NoRelaxation
    ///                      when omitted; not null (not checked)
    /// \param executor      executor of the local solves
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

    /// Sets the 1-based index of the first coupled step; the steps before it run the macro solver
    /// alone. 0 (the default) and 1 couple from the first step.
    ///
    /// \param step  index of the step [-]
    void set_coupling_start_step(int step) { coupling_start_step_ = step; }
    /// Sets the size of the macro section, which scales the residual norms (make_scales) and
    /// goes to LocalModel::response. A size that is not positive and finite leaves the norms
    /// unscaled.
    ///
    /// \param w  section width [L]; 0.30 by default
    /// \param h  section height [L]; 0.30 by default
    void set_section_dimensions(double w, double h) {
        section_width_ = w;
        section_height_ = h;
    }
    /// Sets the perturbation of the generalized strain that LocalModel::response uses for
    /// finite-difference tangents.
    ///
    /// \param h  perturbation [units of e]; 1e-6 by default
    void set_tangent_perturbation(double h) { tangent_perturbation_ = h; }
    /// Sets the tangent mode requested from every local model that has set_tangent_mode, before
    /// each of its solves; TangentMode::condensed by default.
    void set_local_tangent_computation_mode(TangentMode mode)
    {
        local_tangent_computation_mode_ = mode;
    }
    /// Sets the finite-difference settings handed to every local model that has set_fd_tangent,
    /// before each of its solves.
    void set_local_finite_difference_tangent_settings(
        FdTangentOptions settings)
    {
        local_fd_tangent_settings_ = settings;
    }
    /// Sets the backtracking of a failed two-way macro solve: attempt k blends the predicted laws
    /// toward the baseline with α = factorᵏ (perform_iterated_two_way_fe2_, step 4).
    ///
    /// \param attempts  number of attempts [-]; a negative value counts as 0, which disables it
    /// \param factor    blend factor [-], clamped to [0, 1]
    void set_macro_failure_backtracking(int attempts, double factor = 0.5)
    {
        macro_failure_backtrack_attempts_ = std::max(0, attempts);
        macro_failure_backtrack_factor_ = std::clamp(factor, 0.0, 1.0);
    }
    /// Sets the macro cutback of a two-way iteration: after a failed macro solve, attempt k
    /// reaches the same target t₁ in steps of Δ · factorᵏ (perform_iterated_two_way_fe2_,
    /// step 3). It needs the step-size interface of the macro solver. With factor = 0 an attempt
    /// has a zero increment and takes one step() with the increment of the stored checkpoint.
    ///
    /// \param attempts  number of attempts [-]; a negative value counts as 0, which disables it
    /// \param factor    reduction factor [-], clamped to [0, 1]
    void set_macro_step_cutback(int attempts, double factor = 0.5)
    {
        macro_step_cutback_attempts_ = std::max(0, attempts);
        macro_step_cutback_factor_ = std::clamp(factor, 0.0, 1.0);
    }
    /// Sets the retries of a one-way step after a local failure: retry k takes one macro step of
    /// max(min_increment, Δ₀ · factorᵏ) from the start of the step
    /// (perform_one_way_downscaling_). It needs the step-size interface of the macro solver.
    ///
    /// \param attempts       number of retries [-]; a negative value counts as 0, which disables
    ///                       them
    /// \param factor         reduction factor [-], clamped to [0, 1]
    /// \param min_increment  smallest increment [T or -]; 0 (or negative) sets no bound
    void set_one_way_micro_cutback(int attempts,
                                   double factor = 0.5,
                                   double min_increment = 0.0)
    {
        one_way_micro_cutback_attempts_ = std::max(0, attempts);
        one_way_micro_cutback_factor_ = std::clamp(factor, 0.0, 1.0);
        one_way_micro_cutback_min_increment_ = std::max(0.0, min_increment);
    }
    /// Sets the adaptive relaxation of a two-way iteration k > 0: when the force residual of a
    /// site exceeds growth_limit times that of the previous iteration, the relaxed iterate is
    /// blended toward the predictor with α = max(min_alpha, factorᵐ), m = 1, …, max_cuts; the
    /// attempt with the smallest residual is kept, and the search stops once the residual is
    /// within growth_limit times the previous one or α reaches min_alpha.
    ///
    /// \param settings  enabled flag and parameters; growth_limit is raised to at least 1,
    ///                  max_cuts to at least 0, and factor and min_alpha are clamped to [0, 1]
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
    /// Sets the regularization of the section tangent of every two-way iterate
    /// (regularize_two_way_tangent_) and of the responses refreshed in the hybrid regime.
    ///
    /// \param settings  mode and parameters; blend_alpha is clamped to [0, 1] and both floors
    ///                  are raised to at least 0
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
    /// Sets the jump limiter of two-way iterates (limit_two_way_feedback_gap_), which bounds the
    /// relative force jump from the last accepted feedback.
    ///
    /// \param settings  enabled flag, limit [-] raised to at least 0 (0 disables it) and
    ///                  min_alpha [-] clamped to [0, 1]
    void set_two_way_feedback_limiter(
        JumpLimit settings)
    {
        settings.limit = std::max(0.0, settings.limit);
        settings.min_alpha = std::clamp(settings.min_alpha, 0.0, 1.0);
        two_way_feedback_limiter_ = settings;
    }
    /// Sets the gap limiter of two-way iterates (limit_two_way_force_gap_to_macro_), which bounds
    /// the scaled gap between the local resultants and the macro section forces. With it on,
    /// every component force residual is at most `limit`, so a limit at or below the component
    /// force tolerance meets that part of the convergence test by construction.
    ///
    /// \param settings  enabled flag, limit [-] raised to at least 0 and min_alpha [-] clamped to
    ///                  [0, 1]; a limit of 0 disables it
    void set_two_way_force_feedback_limiter(
        GapLimit settings)
    {
        settings.limit = std::max(0.0, settings.limit);
        settings.min_alpha = std::clamp(settings.min_alpha, 0.0, 1.0);
        settings.enabled = settings.enabled && settings.limit > 0.0;
        two_way_force_feedback_limiter_ = settings;
    }
    /// Sets the regime of a two-way step: strict (StrictTwoWay, with the optional jump gate),
    /// with the hybrid fallback (HybridObservationWindow) or one-way only (OneWayOnly); see
    /// perform_iterated_two_way_fe2_.
    ///
    /// \param policy  mode and parameters; max_hybrid_steps is raised to at least 0 (0 sets no
    ///                bound), return_steps to at least 1, jump_rtol and residual_rtol [-] to at
    ///                least 0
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
    /// Regime of a two-way step, as set (after its clamps).
    [[nodiscard]] const Recovery&
    two_way_failure_recovery_policy() const noexcept
    {
        return two_way_failure_recovery_policy_;
    }
    /// Sets the predictor filter of two-way iterations (apply_predictor_admissibility_filter_).
    ///
    /// \param min_symmetric_eigenvalue  lower bound on the smallest eigenvalue of the symmetric
    ///                                  part of every predicted tangent [units of D]
    /// \param backtrack_attempts        number of blends [-]; 0 or less disables the filter
    /// \param backtrack_factor          attempt k blends with α = factorᵏ [-], clamped to [0, 1]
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
    /// Sets the options of the local runtime: adaptive activation of sites, reuse of accepted
    /// seed checkpoints, and timing of the local solves.
    void set_local_subproblem_runtime_settings(
        RuntimeOptions settings)
    {
        local_runtime_.set_options(std::move(settings));
        local_runtime_.resize(model_.num_sites());
    }
    /// Sets the norm of the force residual (force_residual_metric_); applies from the next
    /// report.
    void set_force_residual_norm(Norm norm) noexcept {
        force_residual_norm_ = norm;
    }
    /// Sets the norm of the tangent residual (tangent_residual_metric_); applies from the next
    /// report.
    void set_tangent_residual_norm(Norm norm) noexcept {
        tangent_residual_norm_ = norm;
    }

    /// Norm of the force residual; Norm::state_weighted by default.
    [[nodiscard]] Norm force_residual_norm() const noexcept
    {
        return force_residual_norm_;
    }

    /// Norm of the tangent residual; Norm::state_weighted by default.
    [[nodiscard]] Norm tangent_residual_norm()
        const noexcept
    {
        return tangent_residual_norm_;
    }

    /// Bridge, sites and local models.
    [[nodiscard]] ModelT& model() noexcept { return model_; }
    /// Bridge, sites and local models, read-only.
    [[nodiscard]] const ModelT& model() const noexcept { return model_; }

    /// Report of the last step(), initialize_local_models() or restore().
    ///
    /// Read converged together with regime and stop_reason: converged = true with
    /// regime = Regime::hybrid marks a step accepted by the fallback rule without meeting the
    /// exchange tolerance (see the class comment).
    [[nodiscard]] const CouplingReport& report() const noexcept {
        return last_report_;
    }

    /// Responses of the last local solve, in site order, as the local models returned them: in a
    /// two-way step those of the last iteration before relaxation, regularization and limiters,
    /// or those of the evolve_locals solve of a hybrid step; after initialize_local_models() the
    /// initial responses with e_ref set to the macro strain; empty after a macro-only step.
    [[nodiscard]] const std::vector<SectionResponse>&
    responses() const noexcept {
        return last_responses_;
    }

    /// Iterations of the last step, CouplingReport::num_iter [-]: staggered iterations of a
    /// two-way step, 1 for the other steps, 0 after initialize_local_models() or restore().
    [[nodiscard]] int last_staggered_iterations() const noexcept {
        return last_report_.num_iter;
    }

    /// Name of the relaxation prototype in force ("none", "constant", "aitken"), or "none"
    /// without one, so that a run log records which policy ran and not only its factor.
    [[nodiscard]] std::string_view relaxation_name() const noexcept {
        return relaxation_ ? relaxation_->name() : std::string_view{"none"};
    }

    /// CouplingReport::converged of the last step: true when the step was accepted, including a
    /// two-way step accepted in the hybrid regime without meeting the exchange tolerance.
    [[nodiscard]] bool last_converged() const noexcept {
        return last_report_.converged;
    }

    /// Accepted steps since construction, or since the step count of the restored checkpoint
    /// [-].
    [[nodiscard]] std::size_t num_steps() const noexcept {
        return analysis_steps_;
    }

    /// Per-site runtime services, read-only: activation, seed checkpoints, solve counts and
    /// timings.
    [[nodiscard]] const detail::Runtime<LocalModelT>&
    local_subproblem_runtime() const noexcept
    {
        return local_runtime_;
    }

    /// Per-site runtime services: activation, seed checkpoints, solve counts and timings.
    [[nodiscard]] detail::Runtime<LocalModelT>&
    local_subproblem_runtime() noexcept
    {
        return local_runtime_;
    }

    /// Copies the state of both scales and the responses held.
    ///
    /// \return a valid Checkpoint; see Checkpoint for what it leaves out
    [[nodiscard]] Checkpoint checkpoint() const
    {
        Checkpoint bundle;
        bundle.macro = macro_solver_->checkpoint();
        bundle.locals.reserve(model_.num_sites());
        for (const auto& local_model : model_.locals()) {
            bundle.locals.push_back(
                local_model.checkpoint());
        }
        bundle.responses = last_responses_;
        bundle.accepted = last_converged_responses_;
        bundle.num_steps = analysis_steps_;
        bundle.valid = true;
        return bundle;
    }

    /// Puts back a state made by checkpoint().
    ///
    /// It restores the macro solver, every local model that has a checkpoint in the bundle (with
    /// auto-commit on), the responses held and num_steps(); injects the accepted feedback, or
    /// clears every site when the bundle has none for every site; turns the trial mode of the
    /// macro solver off and resets the report. A bundle with valid = false is ignored.
    ///
    /// \param bundle  checkpoint of this analysis, or of one with the same sites (not checked)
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
            model_.locals()[i].restore(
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

    /// Solves every local model once at the current macro state, before the first coupled
    /// step.
    ///
    /// Each local model is driven by the kinematics of its beam and solved at the current macro
    /// time (solve_locals_once_); then, failed or not, it commits its trial state, turns
    /// auto-commit on and has its response (with e_ref set to the macro strain) and checkpoint
    /// stored as the accepted seed of its site. Nothing is injected into the macro model, and
    /// num_steps() does not change. The report has stop_reason not_run, or init_failed when a
    /// local model failed.
    ///
    /// \param seed_predictor  when true and no local model failed, the responses become the
    ///                        accepted feedback: the predictor of the first two-way step and the
    ///                        reference of the jump limiter
    /// \return true when every local solve succeeded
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

    /// Advances one macro step in the coupling mode of the algorithm.
    ///
    /// Before coupling_start_step, or without sites, the macro solver takes the step alone.
    /// Otherwise the step runs as Coupling::one_way, Coupling::lagged or Coupling::two_way (see
    /// the class comment and perform_one_way_downscaling_, perform_lagged_feedback_ and
    /// perform_iterated_two_way_fe2_). report() describes the outcome.
    ///
    /// \return true when the step was accepted; num_steps() then grows by one. In the two-way
    ///         mode an acceptance in the hybrid regime also returns true.
    /// \throws whatever the macro solver or the bridge throws outside the local solves, such as
    ///         the petsc::Error of a failed DynamicAnalysis step while TSSetErrorIfStepFails is
    ///         on; exceptions of the local solves are caught and reported as failed sites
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
