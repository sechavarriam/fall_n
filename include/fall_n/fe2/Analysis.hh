// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::fe2::Analysis, the driver of a two-scale FE² analysis: a macro beam solver and one
/// local model per coupling site, coupled through homogenized section laws by one-way
/// downscaling, lagged feedback or a two-way staggered fixed point with relaxation, limiters,
/// macro cutback and a fallback regime [FeyelChaboche2000_FE2, KuttlerWall2008_FixedPointFSI,
/// Geers2010_ComputationalHomogenizationTrends]; checkpoints of both scales; a report per step.

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <exception>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/fe2/AnalysisOptions.hh>
#include <fall_n/fe2/Relaxation.hh>
#include <fall_n/fe2/TangentOptions.hh>
#include <fall_n/fe2/RuntimeOptions.hh>
#include <fall_n/fe2/Executor.hh>
#include <fall_n/fe2/RankExecutor.hh>
#include <fall_n/fe2/detail/share_sites.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/fe2/tangent_floor.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/GapScales.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/util/bytes.hh>

namespace fall_n::fe2 {

// Optional capabilities of the macro solver of fe2::Analysis, beyond solve::Checkpointable and
// the step-size interface of solve. NonlinearAnalysis models the first four, DynamicAnalysis
// StepCounting and Silenceable; the analysis reads or calls each member only on a solver that
// models the concept naming it.

/// Macro solver that reports why its last solve stopped through converged_reason(), on a const
/// solver; fe2::Analysis copies it into its report.
///
/// \tparam S  macro solver type
template <typename S>
concept ReasonReporting = requires(const S& solver) { solver.converged_reason(); };

/// Macro solver that reports the iterations of its last solve through num_iter(), on a const
/// solver; fe2::Analysis copies them into its report.
///
/// \tparam S  macro solver type
template <typename S>
concept IterationReporting = requires(const S& solver) { solver.num_iter(); };

/// Macro solver that reports the residual norm of its last solve through residual_norm(),
/// convertible to double, on a const solver; fe2::Analysis copies it into its report.
///
/// \tparam S  macro solver type
template <typename S>
concept ResidualReporting = requires(const S& solver) {
    { solver.residual_norm() } -> std::convertible_to<double>;
};

/// Macro solver that counts its steps through num_steps(), convertible to int; fe2::Analysis
/// records the step it attempts.
///
/// \tparam S  macro solver type
template <typename S>
concept StepCounting = requires(S& solver) {
    { solver.num_steps() } -> std::convertible_to<int>;
};

/// Macro solver whose observers can be kept silent through
/// set_notifications(solve::Notification); fe2::Analysis silences them while a coupled
/// step stays a trial.
///
/// \tparam S  macro solver type
template <typename S>
concept Silenceable = requires(S& solver, solve::Notification notification) {
    solver.set_notifications(notification);
};

/// What fe2::Analysis::initialize keeps of the first solve of the local models.
enum class Seed {
    /// When every local solve succeeds, the responses become the accepted feedback: the
    /// predictor of the first two-way step and the reference of the jump limiter. The default.
    predictor,
    /// The responses are not kept as feedback; the first two-way step starts without a
    /// predictor.
    none
};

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
/// The analysis is configured once, at construction, by AnalysisOptions (options()). step()
/// advances one macro step in the mode AnalysisOptions::coupling:
/// - before AnalysisOptions::start_step, or without sites, the macro solver steps alone.
/// - Coupling::one_way: a macro step with no injected law, then every local model at the macro
///   state reached. Nothing returns to the macro model (step_one_way_).
/// - Coupling::lagged: a macro step with the laws of the previous step, then every local model,
///   whose responses become the laws of the next step (perform_lagged_feedback_).
/// - Coupling::two_way: a staggered fixed point between the macro step and the local models,
///   accepted by the Tolerances AnalysisOptions::rtol, with a fallback regime when it fails
///   (step_two_way_).
///
/// Accepted versus converged: CouplingReport::converged is true whenever
/// step() accepted the step and advanced. In the two-way mode a step accepted by the fallback
/// rule (Recovery mode Regime::hybrid) also reports converged = true, with
/// regime = Regime::hybrid and stop_reason = StopReason::hybrid_done, although the iterates
/// never met the exchange tolerance. Only regime = Regime::strict with
/// stop_reason = StopReason::converged means that the Tolerances accepted the exchange.
/// One-way and lagged steps test no exchange tolerance: converged means that the macro step and
/// every local solve succeeded.
///
/// Threads: the local solves of one pass run through ExecutionPolicy. OpenMPExecutor is rejected at
/// compile time unless thread_safe_local<Local> is true, because PETSc is not thread safe;
/// local models that build PETSc objects run with SerialExecutor. Another executor type is not
/// checked. One thread at a time reads the bridge, whose macro model may call PETSc, so only the
/// local models run concurrently. The responses do not depend on the number of threads.
///
/// Several ranks: RankExecutor solves each local model on one rank. Every rank builds the analysis
/// with all the sites and the local models of its own, and makes the same calls. After each pass
/// the ranks exchange the responses, the messages of the failures and the counters of the runtime,
/// so report() and responses() are the same on all of them. The seconds of the report are those of
/// the calling rank, except the ones of each site. The macro solver of each rank is a copy of the
/// whole macro model, or the part of a model divided among the same ranks.
///
/// Failed macro steps: the cutback, backtracking and fallback branches react to a macro step
/// that returns false. NonlinearAnalysis and DynamicAnalysis return it after they have tried their
/// own profiles and halves of the step, with the macro model back at the start of the step.
///
/// Deviation from [FeyelChaboche2000_FE2]: the local model is a domain of the size of the member
/// driven by the kinematics of the beam, not an RVE driven by the strain of one material
/// point, and the two scales are coupled by a staggered fixed point over whole macro steps, not
/// by a local solve inside every macro Newton iteration.
///
/// \tparam Solver  macro analysis engine; models solve::Checkpointable and
///                       solve::TrialControllable. The mode is chosen at run time, so every
///                       analysis requires the trial-commit control that the two-way mode uses
///                       to leave its macro steps as trial states and commit them itself.
///                       time_step(), set_time_step(), converged_reason(), num_iter(),
///                       residual_norm() and set_notifications() are used when the
///                       engine has them. NonlinearAnalysis and DynamicAnalysis model it.
/// \tparam Bridge  bridge to the macro model with the members that CoupledModel lists
/// \tparam Local   local model; models fe2::LocalModel and has a nested checkpoint_type
/// \tparam ExecutionPolicy     executor (Executor) whose for_each(count, fn) calls fn(i) once for
///                       every i in [0, count); SerialExecutor by default
template <solve::Checkpointable Solver,
          typename Bridge,
          LocalModel Local,
          Executor ExecutionPolicy = SerialExecutor>
    requires solve::TrialControllable<Solver>
class Analysis {
    // OpenMPExecutor only with local models declared thread safe (thread_safe_local).
    static_assert(!std::is_same_v<std::remove_cvref_t<ExecutionPolicy>, OpenMPExecutor> ||
                      thread_safe_local<std::remove_cvref_t<Local>>,
                  "OpenMPExecutor runs local models concurrently and PETSc is not thread "
                  "safe: use SerialExecutor, or set thread_safe_local<L> = true for a local "
                  "model that makes no PETSc calls");

    using model_type = CoupledModel<Bridge, Local>; ///< bridge, sites and local models
    /// Checkpoint of the macro solver.
    using MacroCheckpoint = typename std::remove_cvref_t<Solver>::checkpoint_type;
    /// Checkpoint of one local model.
    using LocalCheckpoint = typename std::remove_cvref_t<Local>::checkpoint_type;

public:
    /// Options of the analysis.
    using options_type = AnalysisOptions;

    /// Copy of the state of both scales, made by checkpoint() and put back by restore().
    ///
    /// It does not hold the CouplingReport, the step counters of the fallback regime, the
    /// relaxation history and tangent scales of the sites, or the state of the local runtime
    /// (activation and seed checkpoints); restore() leaves those as they are. A restart file holds
    /// them too, except the report and the relaxation history, which start with each step.
    struct Checkpoint {
        MacroCheckpoint macro{};                  ///< checkpoint of the macro solver
        std::vector<LocalCheckpoint> locals{};    ///< checkpoints of CoupledModel::locals()
        std::vector<SectionResponse> responses{}; ///< responses of the last local solve
        /// Responses held as the last accepted feedback: the predictor of the next two-way step,
        /// the reference of the jump limiter and the laws that restore() injects.
        std::vector<SectionResponse> accepted{};
        std::size_t num_steps{0}; ///< accepted steps, num_steps() [-]
        bool valid{false};        ///< true when made by checkpoint(); restore() ignores false
    };

private:
    model_type model_;              ///< bridge, sites and local models, owned
    Solver* macro_solver_{nullptr}; ///< macro solver, not owned; outlives the analysis
    ExecutionPolicy executor_{};    ///< executor of the per-site local solves

    /// Options in force, normalized at construction (detail::normalize).
    AnalysisOptions options_{};
    /// Relaxation prototype built from options_.relaxation, owned and not null; every site
    /// relaxes with its own clone (site_relaxations_).
    std::unique_ptr<detail::Relaxer> relaxation_;
    /// One relaxation instance per coupling site, cloned from relaxation_ at first use. The
    /// Aitken relaxer then keeps the history of each site apart from the others; a stateless
    /// one gives the same result as a single shared instance.
    mutable std::vector<std::unique_ptr<detail::Relaxer>> site_relaxations_{};

    /// Relaxation instance of site `site`, cloned from relaxation_ at its first use.
    ///
    /// \param site  index of the site [-]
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

    /// Steps accepted in the hybrid regime since construction [-]; never reset, not by
    /// restore() either.
    int hybrid_window_steps_{0};
    /// Consecutive strict steps after a hybrid step that passed the return test [-].
    int strict_streak_{0};
    std::size_t analysis_steps_{0}; ///< accepted steps [-]

    /// Report of the last step(), initialize() or restore().
    CouplingReport last_report_{};
    /// Responses of the last local solve, accepted or not, in site order.
    std::vector<SectionResponse> last_responses_{};
    /// Feedback held for the next step, in site order: written by initialize (with
    /// Seed::predictor and no failure), by every lagged step (failed responses included), by an
    /// accepted strict two-way step, and by a hybrid step whose evolve_locals solve succeeded at
    /// every site. In the last case it holds responses that never met the exchange tolerance.
    std::vector<SectionResponse> feedback_{};
    /// Reference stiffness of the components of the section tangent of each site, taken at the
    /// first regularization of that site (strain_scale); it makes the tangent floors independent
    /// of the unit system. Kept across restores of the same analysis object.
    std::vector<std::optional<StrainScale>> tangent_scales_{};
    /// Per-site runtime services: adaptive activation, seed checkpoints, solve counts and timings.
    detail::Runtime<Local> local_runtime_{};
    solve::detail::RestartWriter restart_{}; ///< restart file; none by default

    /// Name of the analysis in its restart file.
    static constexpr std::string_view restart_kind = "fe2::Analysis";

    /// Communicator of the ranks that share the sites; PETSC_COMM_SELF when this one solves all.
    [[nodiscard]] MPI_Comm comm_() const noexcept
    {
        if constexpr (SiteOwning<ExecutionPolicy>) {
            return executor_.comm();
        } else {
            return PETSC_COMM_SELF;
        }
    }

    /// Relative force jump between two responses, ‖f_a − f_b‖ / max(q₀, ‖f_a‖, ‖f_b‖) [-], with
    /// q₀ = Tolerances::force_scale.
    ///
    /// The Euclidean norm runs unscaled over components of mixed units (forces and moments).
    [[nodiscard]] double force_gap_(const SectionResponse& a, const SectionResponse& b) const
    {
        const double denom =
            std::max({options_.rtol.force_scale, a.forces.norm(), b.forces.norm()});
        return (a.forces - b.forces).norm() / denom;
    }

    /// Smallest and largest eigenvalue of the symmetric part (D + Dᵀ)/2 of a section tangent
    /// [units of D]; (0, 0) when the eigensolver fails.
    [[nodiscard]] static std::pair<double, double>
    eigenvalue_bounds_(const Eigen::Matrix<double, 6, 6>& tangent)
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
    const StrainScale& tangent_scale_(std::size_t site,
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

    /// Regularizes the section tangent D of a two-way iterate in the mode of
    /// AnalysisOptions::regularization; the resultants are kept.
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
    void regularize_tangent_(std::size_t site,
                             SectionResponse& response,
                             const SectionResponse* reference)
    {
        const auto mode = options_.regularization.mode;
        if (mode == Regularizer::none) {
            return;
        }
        const StrainScale& scale = tangent_scale_(site, response, reference);

        const auto tangent_before = response.tangent;
        const auto forces_before = response.forces;
        auto tangent = tangent_before;

        if ((mode == Regularizer::blend || mode == Regularizer::blend_spectral) &&
            reference != nullptr) {
            const double alpha = std::clamp(options_.regularization.blend_alpha, 0.0, 1.0);
            tangent = alpha * tangent + (1.0 - alpha) * reference->tangent;
        }

        if (mode == Regularizer::spectral_floor || mode == Regularizer::blend_spectral) {
            tangent = floor_spectrum(tangent, scale, options_.regularization.negative_floor,
                                     options_.regularization.positive_floor);
        }

        if (mode == Regularizer::secant_column) {
            // Each component is compared with a fraction of its own reference stiffness,
            // never with a scale built from the other components.
            const double ratio = std::max(0.0, options_.regularization.positive_floor);
            for (int j = 0; j < 6; ++j) {
                const double positive_floor = ratio * scale[j];
                const bool valid_column =
                    response.tangent_column_valid[static_cast<std::size_t>(j)];
                const bool finite_column = tangent.col(j).allFinite();
                const double current_diag = tangent(j, j);
                const bool weak_diag = !std::isfinite(current_diag) ||
                                       std::abs(current_diag) < std::max(positive_floor, 1.0e-12);
                if (valid_column && finite_column && !weak_diag) {
                    continue;
                }

                double floor_value = std::max(positive_floor, 1.0e-12);
                if (std::isfinite(tangent_before(j, j))) {
                    floor_value = std::max(floor_value, std::abs(tangent_before(j, j)));
                }
                if (reference != nullptr && std::isfinite(reference->tangent(j, j))) {
                    floor_value = std::max(floor_value, std::abs(reference->tangent(j, j)));
                }
                if (std::isfinite(response.strain_ref[j]) &&
                    std::abs(response.strain_ref[j]) > 1.0e-14 &&
                    std::isfinite(response.forces[j])) {
                    floor_value = std::max(floor_value,
                                           std::abs(response.forces[j] / response.strain_ref[j]));
                }

                tangent.col(j).setZero();
                tangent(j, j) = floor_value;
                response.tangent_column_valid[static_cast<std::size_t>(j)] = true;
                response.column_central[static_cast<std::size_t>(j)] = false;
            }
        }

        const double delta = (tangent - tangent_before).norm();
        if (delta <= 0.0) {
            return;
        }

        const double denom = std::max(1.0, tangent_before.norm());
        const auto pre_bounds = eigenvalue_bounds_(tangent_before);
        response.tangent = tangent;
        response.forces = forces_before;
        response.consistent = false;
        response.regularized = true;
        switch (mode) {
        case Regularizer::blend:
            response.correction = Correction::blend;
            break;
        case Regularizer::spectral_floor:
            response.correction = Correction::spectral_floor;
            break;
        case Regularizer::blend_spectral:
            response.correction = Correction::blend_spectral;
            break;
        case Regularizer::secant_column:
            response.correction = Correction::secant_column;
            break;
        case Regularizer::none:
            break;
        }
        response.change.before.lowest = pre_bounds.first;
        response.change.before.highest = pre_bounds.second;
        response.change.relative = delta / denom;
        response.change.force_norm = (response.forces - forces_before).norm();
        refresh_spectrum(response);
        response.change.after.lowest = response.spectrum.lowest;
        response.change.after.highest = response.spectrum.highest;
    }

    /// Jump limiter: pulls a two-way iterate R toward the last accepted feedback A of its site
    /// when their relative force jump exceeds the limit.
    ///
    /// With a JumpLimit, a reference and limit > 0: if g = force_gap_(R, A) > limit, R
    /// becomes α R + (1 − α) A (detail::blend, resultants and tangent) with
    /// α = clamp(limit / g, min_alpha, 1), marked not consistent with the correction
    /// jump_limiter. With min_alpha > limit / g the jump stays above the limit.
    ///
    /// \param response            iterate R, changed in place
    /// \param accepted_reference  last accepted feedback of the site, or null
    void limit_jump_(SectionResponse& response, const SectionResponse* accepted_reference) const
    {
        if (!options_.jump_limit || accepted_reference == nullptr) {
            return;
        }

        const double limit = std::max(0.0, options_.jump_limit->limit);
        if (limit <= 0.0) {
            return;
        }

        const double gap = force_gap_(response, *accepted_reference);
        if (!std::isfinite(gap) || gap <= limit) {
            return;
        }

        double alpha = limit / gap;
        alpha = std::clamp(alpha, options_.jump_limit->min_alpha, 1.0);
        if (alpha >= 1.0) {
            return;
        }

        detail::blend(response, *accepted_reference, alpha);
        response.correction = Correction::jump_limiter;
        response.consistent = false;
        refresh_spectrum(response);
    }

    /// Gap limiter: pulls the resultants f of a two-way iterate toward the macro section forces
    /// f_mac of its site when their scaled gap exceeds the limit; the tangent is kept.
    ///
    /// With a GapLimit and limit > 0, g is the larger of the force residual and the
    /// largest component residual (force_residual_metric_ with the scales W of the force norm).
    /// If g > limit: f ← f_mac + α (f − f_mac) with α = clamp(limit / g, min_alpha, 1), then every
    /// component with |W_i (f_i − f_mac,i)| > limit · max(q₀, |W_i f_mac,i|), with q₀ =
    /// Tolerances::force_scale, is clipped to that bound. Every component residual is then at most
    /// the limit, whatever the local model returned (unless min_alpha = 1, which leaves f as it
    /// is). The response is marked regularized and not consistent, with the correction
    /// gap_limiter.
    ///
    /// \param response     iterate, changed in place
    /// \param macro_state  macro state of the site, solved with the predictor injected
    void limit_gap_(SectionResponse& response, const SectionState& macro_state) const
    {
        if (!options_.gap_limit) {
            return;
        }

        const double limit = std::max(0.0, options_.gap_limit->limit);
        if (limit <= 0.0) {
            return;
        }

        const auto scales = force_weights_(macro_state);
        const auto metrics = measure_gap(macro_state.forces, response.forces, scales);
        const double gap = std::max(metrics.gap, metrics.max_gap);
        if (!std::isfinite(gap) || gap <= limit) {
            return;
        }

        double alpha = limit / gap;
        alpha = std::clamp(alpha, options_.gap_limit->min_alpha, 1.0);
        if (alpha >= 1.0) {
            return;
        }

        const auto forces_before = response.forces;
        response.forces = macro_state.forces + alpha * (response.forces - macro_state.forces);
        for (int i = 0; i < 6; ++i) {
            const auto index = static_cast<std::size_t>(i);
            const double scale = scales.vector[index];
            if (!(std::isfinite(scale) && std::abs(scale) > 1.0e-30)) {
                continue;
            }
            const double lhs = macro_state.forces[i] * scale;
            const double rhs = response.forces[i] * scale;
            const double denom = std::max(scales.floor, std::abs(lhs));
            const double max_delta = limit * denom;
            const double delta = rhs - lhs;
            if (std::abs(delta) <= max_delta) {
                continue;
            }
            const double clipped = lhs + std::copysign(max_delta, delta);
            response.forces[i] = clipped / scale;
        }
        response.correction = Correction::gap_limiter;
        response.regularized = true;
        response.consistent = false;
        response.change.force_norm = (response.forces - forces_before).norm();
        refresh_spectrum(response);
    }

    /// Scales of `norm` for the section of this analysis at a macro state: make_scales with the
    /// section width and height, the macro strain and the macro forces, and the floor of the gaps.
    [[nodiscard]] GapScales
    residual_scales_(Norm norm, const SectionState& macro_state, double floor) const
    {
        auto scales = make_scales(norm, options_.section.width, options_.section.height,
                                  macro_state.strain, macro_state.forces);
        scales.floor = floor;
        return scales;
    }

    /// Scales of a force residual at a macro state (residual_scales_).
    [[nodiscard]] GapScales force_weights_(const SectionState& macro_state) const
    {
        return residual_scales_(options_.force_norm, macro_state, options_.rtol.force_scale);
    }

    /// Scales of a tangent residual at a macro state (residual_scales_).
    [[nodiscard]] GapScales tangent_weights_(const SectionState& macro_state) const
    {
        return residual_scales_(options_.tangent_norm, macro_state, options_.rtol.tangent_scale);
    }

    /// Writes the two residual norms into `report` and sets its per-step fields of the attempted
    /// macro state, relaxation, predictor filter, regime, feedback and cutbacks to their initial
    /// values.
    static void initialize_report_norms_(CouplingReport& report, Norm force_norm, Norm tangent_norm)
    {
        report.force_norm = force_norm;
        report.tangent_norm = tangent_norm;
        report.attempted.reset();
        report.adaptive.applied = false;
        report.adaptive.num_cuts = 0;
        report.adaptive.alpha = 1.0;
        report.predictor.applied = false;
        report.predictor.satisfied = true;
        report.predictor.num_cuts = 0;
        report.predictor.last_alpha = 1.0;
        report.regime = Regime::strict;
        report.feedback = Feedback::none;
        report.hybrid.active = false;
        report.hybrid.reason.clear();
        report.hybrid.retried = false;
        report.replay_status.clear();
        report.force_jump = 0.0;
        report.return_ready = false;
        report.macro_cutback.num_cuts = 0;
        report.macro_cutback.succeeded = false;
        report.macro_cutback.last_factor = 1.0;
        report.macro_cutback.initial_increment = 0.0;
        report.macro_cutback.last_increment = 0.0;
        report.local_cutback.num_cuts = 0;
        report.local_cutback.succeeded = false;
        report.local_cutback.last_factor = 1.0;
        report.local_cutback.initial_increment = 0.0;
        report.local_cutback.last_increment = 0.0;
        report.local_cutback.num_failed = 0;
        report.predictor.inadmissible.clear();
        report.records.clear();
    }

    /// Copies the converged reason, the iteration count and the residual norm of the last macro
    /// solve into the report, each one when the macro solver has it.
    void record_macro_solve_()
    {
        if constexpr (ReasonReporting<Solver>) {
            last_report_.macro.reason = static_cast<int>(macro_solver_->converged_reason());
        }
        if constexpr (IterationReporting<Solver>) {
            last_report_.macro.num_iter = static_cast<int>(macro_solver_->num_iter());
        }
        if constexpr (ResidualReporting<Solver>) {
            last_report_.macro.residual_norm = macro_solver_->residual_norm();
        }
    }

    /// Records in the report the time and the step number that the macro solver reached in the
    /// step being attempted; they stay in the report when the step is later undone.
    void record_attempt_()
    {
        Attempt attempt{.time = macro_solver_->time()};
        if constexpr (StepCounting<Solver>) {
            attempt.step = macro_solver_->num_steps();
        }
        last_report_.attempted = attempt;
    }

    /// Force residual between the macro section forces f_mac and the local resultants f,
    ///     r_f = ‖W (f_mac − f)‖ / max(q₀, ‖W f_mac‖, ‖W f‖)   [-],
    /// with W the diagonal scales of the force norm at the macro state and q₀ the force scale of
    /// the tolerances (force_weights_).
    ///
    /// \param macro_state        macro state of the site
    /// \param response           local response of the site
    /// \param component_scales   receives the diagonal of W when not null
    /// \param max_component_gap  receives max_i |W_i (f_mac,i − f_i)| / max(q₀, |W_i f_mac,i|,
    ///                           |W_i f_i|) [-] when not null
    /// \return r_f
    [[nodiscard]] double force_residual_metric_(const SectionState& macro_state,
                                                const SectionResponse& response,
                                                std::array<double, 6>* component_scales = nullptr,
                                                double* max_component_gap = nullptr) const
    {
        const auto scales = force_weights_(macro_state);
        const auto metrics = measure_gap(macro_state.forces, response.forces, scales);
        if (component_scales) {
            *component_scales = metrics.component_scales;
        }
        if (max_component_gap) {
            *max_component_gap = metrics.max_gap;
        }
        return metrics.gap;
    }

    /// Tangent residual between two section tangents,
    ///     r_D = ‖D̃ − D̃_prev‖_F / max(D₀, ‖D̃‖_F, ‖D̃_prev‖_F)   [-],
    /// with D̃_ij = r_i D_ij c_j, r, c the row and column scales of the tangent norm at the
    /// macro state and D₀ the tangent scale of the tolerances (tangent_weights_).
    ///
    /// \param macro_state     macro state of the site
    /// \param current         response with the tangent D
    /// \param previous        response with the tangent D_prev
    /// \param row_scales      receives r when not null
    /// \param column_scales   receives c when not null
    /// \param max_column_gap  receives the largest relative gap of one column of D̃ [-] when not
    ///                        null
    /// \return r_D
    [[nodiscard]] double tangent_residual_metric_(const SectionState& macro_state,
                                                  const SectionResponse& current,
                                                  const SectionResponse& previous,
                                                  std::array<double, 6>* row_scales = nullptr,
                                                  std::array<double, 6>* column_scales = nullptr,
                                                  double* max_column_gap = nullptr) const
    {
        const auto scales = tangent_weights_(macro_state);
        const auto metrics = measure_gap(current.tangent, previous.tangent, scales);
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
        return status == ResponseStatus::not_ready || status == ResponseStatus::solve_failed ||
               status == ResponseStatus::invalid_operator;
    }

    /// Adds one response to the failure count and list and to the regularization count of
    /// `report`.
    static void count_response_(CouplingReport& report, const SectionResponse& response)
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
    [[nodiscard]] double max_force_gap_(const std::vector<SectionResponse>& a,
                                        const std::vector<SectionResponse>& b) const
    {
        if (a.size() != b.size()) {
            return std::numeric_limits<double>::infinity();
        }

        double gap = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            gap = std::max(gap, force_gap_(a[i], b[i]));
        }
        return gap;
    }

    /// True when the smallest eigenvalue of the symmetric part of the predicted tangent is at
    /// least `min_eigen` [units of D].
    [[nodiscard]] static bool is_admissible_(const SectionResponse& response, double min_eigen)
    {
        return response.spectrum.lowest >= min_eigen;
    }

    /// True when every predicted response is admissible (is_admissible_).
    ///
    /// \param responses           predicted responses
    /// \param min_eigen           PredictorFilter::min_eigen [units of D]
    /// \param inadmissible_sites  when not null, cleared and filled with the sites that fail
    [[nodiscard]] static bool
    predictor_is_admissible_(const std::vector<SectionResponse>& responses,
                             double min_eigen,
                             std::vector<Site>* inadmissible_sites = nullptr)
    {
        bool admissible = true;
        if (inadmissible_sites) {
            inadmissible_sites->clear();
        }

        for (const auto& response : responses) {
            if (!is_admissible_(response, min_eigen)) {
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
    filter_baseline_(const std::vector<SectionResponse>& predictor,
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

    /// Predictor filter (AnalysisOptions::predictor): when some predicted tangent has a
    /// symmetric part whose smallest eigenvalue is below PredictorFilter::min_eigen, blends the
    /// whole predictor toward the baseline.
    ///
    /// Attempt k = 1, …, max_cuts replaces every predicted response P_i by α P_i + (1 − α) B_i
    /// (detail::blend) with α = cut_factorᵏ, and stops at the first admissible set. When no attempt
    /// is admissible the predictor keeps the blend of the last attempt and the report marks the
    /// filter unsatisfied; without a baseline for every site the predictor is left as it is and
    /// marked the same way. Blending toward the zero baseline scales the tangent by α, so it can
    /// reach admissibility only for a negative bound. The filter does nothing when it is off or
    /// the predictor does not have one response per site. The report lists the sites found
    /// inadmissible before filtering.
    ///
    /// \param predictor  predicted responses, changed in place
    /// \param baseline   baseline B from filter_baseline_
    void filter_predictor_(std::vector<SectionResponse>& predictor,
                           const std::vector<SectionResponse>& baseline)
    {
        last_report_.predictor.inadmissible.clear();
        last_report_.predictor.satisfied = true;

        if (!options_.predictor || predictor.size() != model_.num_sites()) {
            return;
        }
        const PredictorFilter& filter = *options_.predictor;

        if (predictor_is_admissible_(predictor, filter.min_eigen,
                                     &last_report_.predictor.inadmissible)) {
            return;
        }

        const auto inadmissible = last_report_.predictor.inadmissible;

        last_report_.predictor.applied = true;
        last_report_.predictor.satisfied = false;

        if (baseline.size() != model_.num_sites()) {
            return;
        }

        auto filtered = predictor;
        for (int attempt = 1; attempt <= filter.max_cuts; ++attempt) {
            const double alpha = std::pow(filter.cut_factor, attempt);
            filtered = predictor;
            for (std::size_t i = 0; i < filtered.size(); ++i) {
                detail::blend(filtered[i], baseline[i], alpha);
            }
            last_report_.predictor.num_cuts = attempt;
            last_report_.predictor.last_alpha = alpha;

            if (predictor_is_admissible_(filtered, filter.min_eigen,
                                         &last_report_.predictor.inadmissible)) {
                predictor = std::move(filtered);
                last_report_.predictor.inadmissible = inadmissible;
                last_report_.predictor.satisfied = true;
                return;
            }
        }

        predictor = std::move(filtered);
        last_report_.predictor.inadmissible = inadmissible;
    }

    /// Trial mode of the macro solver. With `enabled`, accepted macro steps stay trial states
    /// (solve::CommitRule::manual) and the observers of the solver are not notified; without,
    /// the solver commits and notifies. The observers are silenced only when the solver models
    /// Silenceable.
    void set_trial_mode_(bool enabled)
    {
        macro_solver_->set_commit_rule(enabled ? solve::CommitRule::manual
                                               : solve::CommitRule::automatic);

        if constexpr (Silenceable<Solver>) {
            macro_solver_->set_notifications(enabled ? solve::Notification::off
                                                     : solve::Notification::on);
        }
    }

    /// Injects the last accepted feedback at every site, or clears the law of every site when
    /// that feedback does not have one response per site.
    void restore_injection_()
    {
        if (feedback_.size() == model_.num_sites()) {
            for (const auto& response : feedback_) {
                model_.bridge().inject(response);
            }
            return;
        }

        for (const auto& site : model_.sites()) {
            model_.bridge().clear(site);
        }
    }

    /// True when there are sites and the step about to run, number num_steps() + 1, is at or
    /// after AnalysisOptions::start_step.
    [[nodiscard]] bool can_couple_() const
    {
        return model_.num_sites() > 0 &&
               static_cast<int>(analysis_steps_) + 1 >= options_.start_step;
    }

    /// Copies the counters and timings of the local runtime into the report, those of the sites of
    /// every rank.
    void sync_runtime_()
    {
        detail::share_sites(executor_, local_runtime_.records());
        local_runtime_.populate_report(last_report_);
    }

    /// Calls fn(i, local) for every site i that has its local model on this rank. An exception on
    /// one rank is thrown on all of them.
    template <typename Fn>
    void visit_locals_(Fn&& fn)
    {
        const auto visit = [&] {
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                if (Local* const local_model = model_.local(i)) {
                    fn(i, *local_model);
                }
            }
        };
        if constexpr (SiteOwning<ExecutionPolicy>) {
            petsc::detail::run_on_ranks(executor_.comm(), visit);
        } else {
            visit();
        }
    }

    /// Checkpoints of the local models of this rank, in the order of CoupledModel::locals().
    [[nodiscard]] std::vector<LocalCheckpoint> save_locals_() const
    {
        std::vector<LocalCheckpoint> saves;
        saves.reserve(model_.locals().size());
        for (const auto& local_model : model_.locals()) {
            saves.push_back(local_model.checkpoint());
        }
        return saves;
    }

    /// Appends the bytes of a list of responses.
    static void write_responses_(util::ByteWriter& out,
                                 const std::vector<SectionResponse>& responses)
    {
        out.write(std::uint64_t{responses.size()});
        for (const auto& response : responses) {
            mat::detail::write_value(out, response);
        }
    }

    /// The list of responses that write_responses_ appended.
    [[nodiscard]] std::vector<SectionResponse> read_responses_(util::ByteReader& in) const
    {
        std::uint64_t count = 0;
        in.read(count);
        if (count > std::uint64_t{model_.num_sites()}) {
            throw Error{ErrorKind::io, "fall_n::fe2::Analysis: the bytes are of another analysis"};
        }
        std::vector<SectionResponse> responses(static_cast<std::size_t>(count));
        for (auto& response : responses) {
            mat::detail::read_value(in, response);
        }
        return responses;
    }

    /// Writes the restart file after an accepted step, when there is one and the step is one of
    /// those to write.
    void write_restart_() const
    {
        if constexpr (solve::ArchivableCheckpoint<MacroCheckpoint> &&
                      solve::ArchivableCheckpoint<LocalCheckpoint>) {
            restart_.write(comm_(), restart_kind, static_cast<std::int64_t>(analysis_steps_),
                           [this](util::ByteWriter& out) {
                               const Checkpoint kept = checkpoint();
                               out.write(std::uint64_t{model_.num_sites()});
                               out.write(std::uint64_t{kept.locals.size()});
                               kept.macro.write(out);
                               for (const auto& local : kept.locals) {
                                   local.write(out);
                               }
                               write_responses_(out, kept.responses);
                               write_responses_(out, kept.accepted);
                               out.write(std::uint64_t{kept.num_steps});
                               out.write(hybrid_window_steps_);
                               out.write(strict_streak_);
                               out.write(std::uint64_t{tangent_scales_.size()});
                               for (const auto& scale : tangent_scales_) {
                                   out.write(scale.has_value());
                                   mat::detail::write_value(out,
                                                            scale.value_or(StrainScale::Zero()));
                               }
                               local_runtime_.write(out);
                           });
        }
    }

    /// Puts back the checkpoints of save_locals_ and the automatic commit rule.
    void restore_locals_(const std::vector<LocalCheckpoint>& saves)
    {
        auto& local_models = model_.locals();
        for (std::size_t k = 0; k < local_models.size() && k < saves.size(); ++k) {
            local_models[k].restore(saves[k]);
            local_models[k].set_commit_rule(solve::CommitRule::automatic);
        }
    }

    /// Macro state of every site at the current macro displacement, each read on the rank of its
    /// site.
    [[nodiscard]] std::vector<SectionState> read_sites_()
    {
        std::vector<SectionState> states(model_.num_sites());
        const auto read = [&](std::size_t i) {
            states[i] = model_.bridge().extract(model_.site(i));
        };
        if constexpr (SiteOwning<ExecutionPolicy>) {
            petsc::detail::run_on_ranks(executor_.comm(),
                                        [&] { executor_.for_each(model_.num_sites(), read); });
            detail::share_sites(executor_, std::span{states});
        } else {
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                read(i);
            }
        }
        return states;
    }

    /// Checks that every site has its local model on the rank that solves it, and on no other.
    ///
    /// \throws fall_n::Error of kind usage, on every rank, when one does not
    void check_sites_() const
    {
        const auto check = [&] {
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                bool is_here = true;
                if constexpr (SiteOwning<ExecutionPolicy>) {
                    int rank = 0;
                    MPI_Comm_rank(executor_.comm(), &rank);
                    is_here = executor_.owner(i) == rank;
                }
                if (is_here != (model_.local(i) != nullptr)) {
                    throw Error{ErrorKind::usage,
                                std::format("fall_n::fe2::Analysis: site {} {}", i,
                                            is_here
                                                ? "has no local model on the rank that solves it"
                                                : "has a local model on a rank that does not "
                                                  "solve it")};
                }
            }
        };
        if constexpr (SiteOwning<ExecutionPolicy>) {
            petsc::detail::run_on_ranks(executor_.comm(), check);
        } else {
            check();
        }
    }

    /// Closes the step of every local model: commits its trial state, sets the automatic commit
    /// rule and calls finish_step(time).
    ///
    /// \param time                macro time or control parameter of the step [T or -]
    /// \param accepted_responses  when not null, response i and the checkpoint of local model i
    ///                            are also stored in the local runtime as the accepted response
    ///                            and seed of site i
    void finalize_local_models_(double time,
                                const std::vector<SectionResponse>* accepted_responses = nullptr)
    {
        local_runtime_.resize(model_.num_sites());
        visit_locals_([&](std::size_t i, Local& local_model) {
            local_model.commit();
            local_model.set_commit_rule(solve::CommitRule::automatic);
            local_model.finish_step(time);
            if (accepted_responses != nullptr && i < accepted_responses->size()) {
                auto macro_state = model_.bridge().extract(model_.site(i));
                local_runtime_.save_accepted(i, local_model, (*accepted_responses)[i], macro_state);
            }
        });
    }

    /// Injects `responses` when there is one per site; otherwise clears the law of every site.
    void inject_or_clear_(const std::vector<SectionResponse>& responses)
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
    void configure_tangent_(Local& local_model) const
    {
        if constexpr (TangentSelectable<Local>) {
            local_model.set_tangent_mode(options_.tangent.mode);
        }
        if constexpr (FdTangentSettable<Local>) {
            local_model.set_fd_tangent(options_.tangent.fd);
        }
    }

    /// Macro state of a site, read from the bridge by one thread at a time.
    ///
    /// The site loops may run on several threads, and a bridge need not allow concurrent reads:
    /// BeamBridge reads a PETSc vector and evaluates sections that store their last evaluation.
    ///
    /// \param site_index     index of the site [-]
    /// \param bridge_access  mutex of the site loop, held during the read
    /// \return macro strain and resultants of the site
    [[nodiscard]] SectionState extract_site_(std::size_t site_index, std::mutex& bridge_access)
    {
        const std::scoped_lock lock{bridge_access};
        return model_.bridge().extract(model_.site(site_index));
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
    /// \param local_model    local model of the site
    /// \param site_index     index of the site [-]
    /// \param bridge_access  mutex of the site loop, held while the bridge is read (see
    ///                       extract_site_) and free while the local model takes the kinematics
    void drive_local_(Local& local_model, std::size_t site_index, std::mutex& bridge_access)
    {
        const auto element_id = model_.site(site_index).element_id;

        if constexpr (LayerDriven<Local> && ProfileBridge<Bridge>) {
            if (local_model.has_layers()) {
                const auto stations = local_model.stations();
                std::unique_lock lock{bridge_access};
                const auto kins =
                    model_.bridge().extract_profile(element_id, std::span<const double>{stations});
                lock.unlock();
                local_model.drive_profile(std::span<const SectionKinematics>{kins});
                return;
            }
        }

        std::unique_lock lock{bridge_access};
        const auto ek = model_.bridge().extract_ends(element_id);
        lock.unlock();
        local_model.drive(ek.face_a, ek.face_b);
    }

    /// True when the macro solver has the step-size interface: time_step() convertible to double
    /// and set_time_step(double). Static and dynamic macro solvers share it: NonlinearAnalysis
    /// reads and sets the increment Δp of the control parameter [-], DynamicAnalysis the time
    /// step Δt [T].
    [[nodiscard]] bool has_step_control_() const
    {
        if constexpr (solve::StepSizeControllable<Solver>) {
            return true;
        } else {
            return false;
        }
    }

    /// Increment of the next macro step, time_step() [T or -], or 0 when the macro solver is no
    /// solve::StepSizeReadable.
    [[nodiscard]] double macro_increment_() const
    {
        if constexpr (solve::StepSizeReadable<Solver>) {
            return macro_solver_->time_step();
        } else {
            return 0.0;
        }
    }

    /// Sets the increment of the next macro step through set_time_step when increment > 0 and the
    /// solver is solve::StepSizeSettable; otherwise does nothing. The value stays set for the
    /// steps that follow.
    ///
    /// \param increment  increment Δp [-] or time step Δt [T]
    void set_macro_increment_(double increment)
    {
        if (!(increment > 0.0)) {
            return;
        }
        if constexpr (solve::StepSizeSettable<Solver>) {
            macro_solver_->set_time_step(increment);
        }
    }

    /// True when the one-way retries can shorten the macro step: the macro solver has the
    /// step-size interface.
    [[nodiscard]] bool can_cut_back_() const { return has_step_control_(); }

    /// Solves every local model once at the current macro state, through the executor.
    ///
    /// For each site it reads the macro state of the site. When the local runtime deactivates
    /// the site, the response is its inactive response (the last accepted one, or a zero law
    /// marked degraded). Otherwise it restores the accepted seed checkpoint of the site when the
    /// runtime keeps one, sets the automatic commit rule, passes the tangent settings, the
    /// kinematics of the beam and (when the local model has set_macro_state) the macro state,
    /// calls solve_step(time) and takes response(width, height, h). A solve whose result
    /// reports converged = false, or that throws, gives a response marked
    /// ResponseStatus::solve_failed; the message of an exception goes to
    /// CouplingReport::failure_messages. e_ref and the frame of the responses are left to the
    /// caller. The report counts of failures and regularizations are reset and recounted from
    /// these responses.
    ///
    /// Under a concurrent executor each call writes only the response, the failure message, the
    /// local model and the runtime entries of its site, and the calls read the bridge in turns.
    ///
    /// \param time        macro time or control parameter of the solve [T or -]
    /// \param responses   resized to one response per site, in site order
    /// \param num_failed  set to the number of hard failures (is_hard_failure_) [-]
    void solve_locals_once_(double time, std::vector<SectionResponse>& responses, int& num_failed)
    {
        local_runtime_.resize(model_.num_sites());
        local_runtime_.reset_records();
        responses.resize(model_.num_sites());
        num_failed = 0;
        last_report_.num_failed = 0;
        last_report_.failure_messages.assign(model_.num_sites(), {});

        std::mutex bridge_access;
        executor_.for_each(model_.num_sites(), [&](std::size_t i) {
            auto response = SectionResponse{};
            response.site = model_.site(i);
            try {
                auto& local_model = *model_.local(i);
                const auto macro_state = extract_site_(i, bridge_access);
                if (!local_runtime_.should_solve(i, macro_state)) {
                    responses[i] = local_runtime_.inactive_response(i, model_.site(i), macro_state);
                    return;
                }

                const bool restored_seed = local_runtime_.restore_seed(i, local_model);
                local_model.set_commit_rule(solve::CommitRule::automatic);
                configure_tangent_(local_model);

                drive_local_(local_model, i, bridge_access);
                if constexpr (MacroAware<Local>) {
                    local_model.set_macro_state(macro_state);
                }

                const auto solve_t0 = std::chrono::steady_clock::now();
                auto result = local_model.solve_step(time);
                const auto solve_t1 = std::chrono::steady_clock::now();
                response = local_model.response(options_.section.width, options_.section.height,
                                                options_.tangent.h);
                response.site = model_.site(i);
                refresh_spectrum(response);
                bool converged = true;
                if constexpr (mat::ConvergenceReport<decltype(result)>) {
                    if (!result.converged) {
                        response.status = ResponseStatus::solve_failed;
                        converged = false;
                    }
                }
                (void)restored_seed;
                local_runtime_.record_solve_attempt(
                    i, std::chrono::duration<double>(solve_t1 - solve_t0).count(), converged);
            } catch (const std::exception& ex) {
                if (i < last_report_.failure_messages.size()) {
                    last_report_.failure_messages[i] = ex.what();
                }
                response.status = ResponseStatus::solve_failed;
                local_runtime_.record_solve_attempt(i, 0.0, false);
            } catch (...) {
                if (i < last_report_.failure_messages.size()) {
                    last_report_.failure_messages[i] = "unknown local-model exception";
                }
                response.status = ResponseStatus::solve_failed;
                local_runtime_.record_solve_attempt(i, 0.0, false);
            }
            responses[i] = response;
        });
        detail::share_sites(executor_, std::span{responses});
        detail::share_sites(executor_, std::span{last_report_.failure_messages});

        last_report_.failed_sites.clear();
        last_report_.num_regularized = 0;
        last_report_.regularized = false;
        for (const auto& response : responses) {
            count_response_(last_report_, response);
        }
        sync_runtime_();
        num_failed = last_report_.num_failed;
    }

    /// Macro step without local solves, for the steps before AnalysisOptions::start_step and for
    /// a model without sites.
    ///
    /// With the trial mode off the macro solver commits the step; the laws held at the sites
    /// stay injected. The report has stop_reason uncoupled, or macro_failed when the step fails.
    ///
    /// \return true when the macro step succeeded
    bool step_uncoupled_()
    {
        set_trial_mode_(false);

        last_report_ = CouplingReport{};
        initialize_report_norms_(last_report_, options_.force_norm, options_.tangent_norm);
        last_responses_.clear();
        last_report_.coupling = options_.coupling;
        last_report_.num_iter = 1;
        last_report_.stop_reason = StopReason::uncoupled;

        const bool ok = macro_solver_->step();
        record_macro_solve_();
        if (ok) {
            record_attempt_();
        }
        last_report_.converged = ok;
        if (!ok) {
            last_report_.stop_reason = StopReason::macro_failed;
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
    /// Retries after a local failure (AnalysisOptions::local_cutback), when the macro solver has
    /// the step-size interface and an increment Δ₀ > 0: attempt k = 1, …, max_cuts restores both
    /// scales from the stored checkpoints and takes one macro step of
    /// Δ_k = max(min_dt, Δ₀ · cut_factorᵏ), so a recovered step ends at t₀ + Δ_k, short of
    /// t₀ + Δ₀; Δ_k stays set in the macro solver for the steps that follow. The retries stop
    /// early when Δ_k is not below the restored increment, when a failure happened at min_dt, or
    /// when cut_factor is 0.
    ///
    /// When the attempts end on a local failure it returns false with stop_reason local_failed:
    /// the local models are back at their stored checkpoints, but the macro solver is not
    /// restored after the last failed attempt and rolled_back stays false. A failed macro step in
    /// a retry restores both scales and sets rolled_back.
    ///
    /// \return true when the step was accepted
    bool step_one_way_()
    {
        last_report_ = CouplingReport{};
        initialize_report_norms_(last_report_, options_.force_norm, options_.tangent_norm);
        last_responses_.clear();
        last_report_.coupling = Coupling::one_way;
        last_report_.regime = Regime::one_way;
        last_report_.feedback = Feedback::cleared;
        last_report_.replay_status = "active";
        last_report_.num_iter = 1;
        last_report_.stop_reason = StopReason::one_way;

        set_trial_mode_(false);
        const auto macro_checkpoint = macro_solver_->checkpoint();
        const std::vector<LocalCheckpoint> local_saves = save_locals_();

        const double base_increment = macro_increment_();
        const bool can_cut = can_cut_back_() && base_increment > 0.0;
        const int cut_limit = can_cut ? std::max(0, options_.local_cutback.max_cuts) : 0;
        const double cutback_factor = std::clamp(options_.local_cutback.cut_factor, 0.0, 1.0);
        const double min_increment = options_.local_cutback.min_dt.value_or(0.0);
        const auto restore_step_start = [&]() {
            macro_solver_->restore(macro_checkpoint);
            restore_locals_(local_saves);
            set_trial_mode_(false);
            inject_or_clear_({});
        };

        double cut_increment = base_increment;
        bool had_failure = false;
        int failed_locals = 0;

        // Attempt 0 takes the increment set in the macro solver; attempt k > 0 starts again
        // from the stored checkpoints with the increment shortened by factor^k.
        for (int attempt = 0; attempt <= cut_limit; ++attempt) {
            if (attempt > 0) {
                restore_step_start();
                const double factor = std::pow(cutback_factor, attempt);
                cut_increment = base_increment * factor;
                if (min_increment > 0.0) {
                    cut_increment = std::max(min_increment, cut_increment);
                }
                if (!(cut_increment > 0.0) ||
                    cut_increment >= macro_increment_() * (1.0 - 1.0e-12)) {
                    break;
                }
                set_macro_increment_(cut_increment);
                last_report_.local_cutback.num_cuts = attempt;
                last_report_.local_cutback.last_factor = factor;
                last_report_.local_cutback.last_increment = cut_increment;
            } else {
                inject_or_clear_({});
                if (can_cut) {
                    last_report_.local_cutback.initial_increment = base_increment;
                    last_report_.local_cutback.last_increment = base_increment;
                }
            }

            if (!macro_solver_->step()) {
                record_macro_solve_();
                last_report_.converged = false;
                last_report_.stop_reason = StopReason::macro_failed;
                if (attempt > 0) {
                    last_report_.rolled_back = true;
                    restore_step_start();
                }
                return false;
            }
            record_macro_solve_();
            record_attempt_();

            auto t0 = std::chrono::steady_clock::now();
            std::vector<SectionResponse> responses;
            solve_locals_once_(macro_solver_->time(), responses, last_report_.num_failed);
            last_responses_ = responses;

            if (last_report_.num_failed == 0) {
                finalize_local_models_(macro_solver_->time(), &responses);
                sync_runtime_();
                auto t1 = std::chrono::steady_clock::now();
                last_report_.local_seconds += std::chrono::duration<double>(t1 - t0).count();
                last_report_.converged = true;
                last_report_.stop_reason = StopReason::one_way;
                if (had_failure) {
                    last_report_.local_cutback.succeeded = true;
                    last_report_.local_cutback.num_failed = failed_locals;
                    last_report_.replay_status = "one_way_micro_cutback_recovered";
                }
                ++analysis_steps_;
                return true;
            }

            had_failure = true;
            failed_locals = std::max(failed_locals, last_report_.num_failed);
            restore_locals_(local_saves);
            sync_runtime_();
            auto t1 = std::chrono::steady_clock::now();
            last_report_.local_seconds += std::chrono::duration<double>(t1 - t0).count();

            if (attempt >= cut_limit || !can_cut || cutback_factor <= 0.0 ||
                (min_increment > 0.0 && cut_increment <= min_increment * (1.0 + 1.0e-12))) {
                break;
            }
        }

        last_report_.converged = false;
        last_report_.stop_reason = StopReason::local_failed;
        last_report_.local_cutback.num_failed = failed_locals;
        if (had_failure && cut_limit > 0) {
            last_report_.replay_status = "one_way_micro_cutback_failed";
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
        initialize_report_norms_(last_report_, options_.force_norm, options_.tangent_norm);
        last_responses_.clear();
        last_report_.coupling = Coupling::lagged;
        last_report_.num_iter = 1;
        last_report_.stop_reason = StopReason::lagged_done;

        set_trial_mode_(false);
        if (!macro_solver_->step()) {
            record_macro_solve_();
            last_report_.converged = false;
            last_report_.stop_reason = StopReason::macro_failed;
            return false;
        }
        record_macro_solve_();
        record_attempt_();

        auto t0 = std::chrono::steady_clock::now();
        std::vector<SectionResponse> responses;
        solve_locals_once_(macro_solver_->time(), responses, last_report_.num_failed);
        last_responses_ = responses;

        last_report_.residuals.assign(model_.num_sites(), Residuals{});
        last_report_.spectra.assign(model_.num_sites(), Spectrum{});
        last_report_.force_scales.assign(model_.num_sites(),
                                         std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
        last_report_.row_scales.assign(model_.num_sites(),
                                       std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
        last_report_.column_scales.assign(model_.num_sites(),
                                          std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});

        const std::vector<SectionState> macro_states = read_sites_();
        for (std::size_t i = 0; i < model_.num_sites(); ++i) {
            const SectionState& macro_state = macro_states[i];
            responses[i].strain_ref = macro_state.strain;
            model_.bridge().inject(responses[i]);
            last_report_.residuals[i].force =
                force_residual_metric_(macro_state, responses[i], &last_report_.force_scales[i],
                                       &last_report_.residuals[i].component);
            last_report_.spectra[i].lowest = responses[i].spectrum.lowest;
            last_report_.spectra[i].highest = responses[i].spectrum.highest;
            last_report_.spectra[i].trace = responses[i].spectrum.trace;
            last_report_.spectra[i].num_nonpositive = responses[i].spectrum.num_nonpositive;
            last_report_.worst.force =
                std::max(last_report_.worst.force, last_report_.residuals[i].force);
            last_report_.worst.component =
                std::max(last_report_.worst.component, last_report_.residuals[i].component);
        }

        finalize_local_models_(macro_solver_->time(), &responses);
        sync_runtime_();
        auto t1 = std::chrono::steady_clock::now();

        feedback_ = responses;
        last_report_.local_seconds = std::chrono::duration<double>(t1 - t0).count();
        last_report_.converged = (last_report_.num_failed == 0);
        if (!last_report_.converged) {
            last_report_.stop_reason = StopReason::local_failed;
        }
        if (last_report_.converged) {
            ++analysis_steps_;
        }
        return last_report_.converged;
    }

    /// Two-way step: a staggered fixed point between the macro step and the local models, with a
    /// fallback regime when it fails [FeyelChaboche2000_FE2, KuttlerWall2008_FixedPointFSI].
    ///
    /// With Recovery mode Regime::one_way the step is a one-way step (step_one_way_,
    /// reported with coupling one_way) with replay_status "one_way_only_completed" or
    /// "one_way_only_failed".
    ///
    /// Otherwise it stores checkpoints of the macro solver and of every local model (manual
    /// commit rule), reads the increment Δ₀ = time_step() when the macro solver has it, fixes
    /// the target t₁ = t₀ + Δ₀ (t₁ = t₀ without a positive Δ₀), turns the trial mode of the
    /// macro solver on and runs iterations k = 0, 1, … up to max(2, AnalysisOptions::max_iter),
    /// stopping at the first accepted iterate, also that of iteration 0. The predictor P of
    /// iteration 0 is the last accepted feedback (none for the first step
    /// unless initialize seeded it); that of iteration k > 0 is the iterate R of iteration
    /// k − 1. One iteration:
    /// 1. Predictor filter (filter_predictor_).
    /// 2. Macro solve from the stored checkpoint with P injected (try_macro_step). With the
    ///    step-size interface and t₁ > t₀ it sets time_step(Δ) and calls step_until(t₁), which
    ///    succeeds when the verdict is not StepVerdict::stop and time() ≥ t₁ − 10⁻¹² (a pause
    ///    before t₁ counts as a failure); otherwise it calls step(). NonlinearAnalysis (Δ = Δp)
    ///    and DynamicAnalysis (Δ = Δt) take the same branch.
    /// 3. Macro cutback (AnalysisOptions::macro_cutback), after a failed solve:
    ///    Δ · cut_factorᵏ for k = 1, …, max_cuts, from the increment Δ of this iteration, each a
    ///    step_until(t₁) in shorter steps to the same target. The first success keeps its
    ///    increment for the later iterations.
    /// 4. Macro backtracking (AnalysisOptions::backtrack), when the solve still fails: for
    ///    k = 1, …, max_cuts, P becomes α P₀ + (1 − α) B (detail::blend), with P₀ the
    ///    predictor before the filter, α = cut_factorᵏ and B the last predictor with which
    ///    the macro solve succeeded in this step (the last accepted feedback at first, a zero law
    ///    when there is none for every site), and steps 2 and 3 run again. When the macro solve
    ///    still fails the iterations end (staggered macro failure).
    /// 5. Local solves through the executor: each local model restored to its stored checkpoint,
    ///    driven by the macro kinematics and solved at the macro time (a site that the local
    ///    runtime deactivates gets its inactive response instead); a failure or an exception
    ///    marks the response solve_failed (without a message). With
    ///    ExchangeStart::last_exchange a GuessKeeping local model starts its iterations from the
    ///    solution it converged to in iteration k − 1.
    /// 6. Per site, in order: e_ref ← macro strain; relaxation R ← relax(R, P) by the Relaxer of
    ///    the site (against a zero law when there is no predictor); adaptive relaxation; tangent
    ///    regularization (regularize_tangent_); jump limiter
    ///    (limit_jump_); gap limiter (limit_gap_); force
    ///    and tangent residuals of R; diagnostics and a SiteRecord.
    /// 7. When a local model failed the iterations end. Otherwise R becomes the next predictor,
    ///    and the iterate is accepted when it meets AnalysisOptions::rtol (detail::is_converged).
    ///
    /// The residuals of step 6 compare the final iterate R with the macro state solved with P:
    ///     r_f = ‖W (f_mac − f_R)‖ / max(q₀, ‖W f_mac‖, ‖W f_R‖),
    ///     r_D = ‖D̃_R − D̃_P‖_F / max(D₀, ‖D̃_R‖_F, ‖D̃_P‖_F)
    /// (force_residual_metric_, tangent_residual_metric_). They are measured after relaxation and
    /// limiters. With a relaxation factor ω < 1, R − P is ω times the update of the local models,
    /// so r_f measures about ω times the defect of the unrelaxed fixed point. The gap limiter
    /// clips f_R toward f_mac, so every component residual is at most its limit whatever the
    /// local models returned. Without a predictor r_D is 0, and only the force residuals are
    /// tested in iteration 0.
    ///
    /// Strict regime. With Recovery mode Regime::strict and strict_jump set, an accepted iterate
    /// whose largest relative force jump from the last accepted feedback (max_force_gap_) exceeds
    /// jump_rtol is rejected: both scales are restored and the report has converged = false,
    /// rolled_back = true, stop_reason max_iter and hybrid.reason
    /// "strict_two_way_force_jump_rejected". Otherwise R is injected for the next step, the macro
    /// solver commits the state it solved with P, the local models close their step, R becomes
    /// the accepted feedback, and the report has converged = true, regime strict, stop_reason
    /// converged, feedback current, replay_status "not_needed" and
    /// force_jump = max_force_gap_(R, previous feedback). return_ready is true before any hybrid
    /// step; after one, it is true once return_steps consecutive strict steps had
    /// worst.force ≤ residual_rtol, force_jump ≤ jump_rtol and finite tangents.
    /// Nothing in this class acts on it.
    ///
    /// Hybrid regime, when no iterate was accepted, with Recovery mode Regime::hybrid and
    /// fewer than max_hybrid_steps hybrid steps since construction (empty sets no bound): both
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
    /// tolerance. hybrid.reason is "micro_solve_failed_advanced_with_last_feedback" when
    /// CouplingReport::num_failed > 0 (the count of the evolve_locals solve when it ran, of the
    /// last iteration otherwise), else "staggered_macro_failed_advanced_with_last_feedback" after
    /// a staggered macro failure, else "max_iterations_advanced_with_last_feedback". The labels
    /// say last_feedback also when the laws were cleared. feedback is last_accepted or cleared
    /// for the law of the macro step, or current once evolve_locals refreshed the feedback, and
    /// hybrid.retried records the retry. force_jump =
    /// max_force_gap_(last iterate, accepted feedback), +∞ without feedback.
    ///
    /// Rejection, when neither regime accepts: both scales are restored, the last accepted
    /// feedback is injected again, and the report has converged = false, rolled_back = true and
    /// stop_reason local_failed, macro_failed or max_iter.
    ///
    /// \return true when the step was accepted, in the strict or in the hybrid regime
    /// \throws whatever the macro solver or the bridge throws outside the local solves; the two
    ///         scales are then left in the middle of the step
    bool step_two_way_()
    {
        if (options_.recovery.mode == Regime::one_way) {
            const bool ok = step_one_way_();
            last_report_.regime = Regime::one_way;
            last_report_.feedback = Feedback::cleared;
            last_report_.hybrid.active = false;
            last_report_.replay_status = ok ? "one_way_only_completed" : "one_way_only_failed";
            return ok;
        }

        last_report_ = CouplingReport{};
        initialize_report_norms_(last_report_, options_.force_norm, options_.tangent_norm);
        last_responses_.clear();
        last_report_.coupling = Coupling::two_way;
        last_report_.regime = Regime::strict;
        last_report_.feedback = Feedback::current;
        last_report_.hybrid.window_steps = hybrid_window_steps_;
        last_report_.hybrid.success_steps = strict_streak_;
        last_report_.num_iter = 0;
        last_report_.stop_reason = StopReason::not_run;

        const auto macro_checkpoint = macro_solver_->checkpoint();
        const double start_time = macro_solver_->time();
        double trial_increment = 0.0;
        bool has_increment = false;
        if constexpr (solve::StepSizeReadable<Solver>) {
            trial_increment = macro_solver_->time_step();
            has_increment = trial_increment > 0.0;
        }
        const double base_increment = trial_increment;
        const double target_time = start_time + (has_increment ? trial_increment : 0.0);
        local_runtime_.resize(model_.num_sites());
        local_runtime_.reset_records();
        for (auto& local_model : model_.locals()) {
            local_model.set_commit_rule(solve::CommitRule::manual);
        }
        const std::vector<LocalCheckpoint> local_saves = save_locals_();
        // Solution of each local model in the last exchange of this step, by position in locals().
        std::vector<std::optional<detail::GuessValue<Local>>> guesses(local_saves.size());
        [[maybe_unused]] const bool keep_guesses =
            options_.exchange_start == ExchangeStart::last_exchange;

        std::vector<SectionResponse> predictor = feedback_;
        std::vector<SectionResponse> current(model_.num_sites());
        std::vector<SectionResponse> success_baseline = feedback_;

        set_trial_mode_(true);

        bool accepted = false;
        bool stagger_failed = false;
        const int max_iter = std::max(2, options_.max_iter);
        std::vector<double> previous_iteration_force_residuals(
            model_.num_sites(), std::numeric_limits<double>::quiet_NaN());

        for (int iter = 0; iter < max_iter; ++iter) {
            last_report_.num_iter = iter + 1;

            std::vector<SectionResponse> active_predictor = predictor;
            const auto filter_base = filter_baseline_(active_predictor, success_baseline);
            filter_predictor_(active_predictor, filter_base);
            // One macro solve from the stored checkpoint with `candidate` injected: step_until(t₁)
            // in steps of `cut_increment` with the step-size interface, else one step().
            auto try_macro_step = [&](const std::vector<SectionResponse>& candidate,
                                      double cut_increment) -> bool {
                macro_solver_->restore(macro_checkpoint);
                if constexpr (solve::StepSizeSettable<Solver>) {
                    if (cut_increment > 0.0) {
                        macro_solver_->set_time_step(cut_increment);
                    }
                }
                inject_or_clear_(candidate);
                const auto macro_t0 = std::chrono::steady_clock::now();
                bool ok = false;
                if constexpr (solve::StepSizeControllable<Solver>) {
                    if (cut_increment > 0.0 && target_time > start_time) {
                        const auto verdict = macro_solver_->step_until(target_time);
                        ok = verdict != solve::StepVerdict::stop &&
                             macro_solver_->time() >= target_time - 1.0e-12;
                    } else {
                        ok = macro_solver_->step();
                    }
                } else {
                    ok = macro_solver_->step();
                }
                const auto macro_t1 = std::chrono::steady_clock::now();
                last_report_.macro_seconds +=
                    std::chrono::duration<double>(macro_t1 - macro_t0).count();
                record_macro_solve_();
                return ok;
            };
            // Macro solve with cutback: after a failure, increment · factor^k toward the same
            // target; a success keeps the shorter increment for the later iterations.
            auto try_macro_with_cutback =
                [&](const std::vector<SectionResponse>& candidate) -> bool {
                const double first_increment = trial_increment;
                if (has_increment) {
                    last_report_.macro_cutback.initial_increment = base_increment;
                    last_report_.macro_cutback.last_increment = first_increment;
                }

                bool ok = try_macro_step(candidate, trial_increment);
                if (ok) {
                    return true;
                }

                if (!has_increment || options_.macro_cutback.max_cuts <= 0) {
                    return false;
                }

                for (int attempt = 1; attempt <= options_.macro_cutback.max_cuts; ++attempt) {
                    const double factor = std::pow(options_.macro_cutback.cut_factor, attempt);
                    const double cut_increment = first_increment * factor;
                    last_report_.macro_cutback.num_cuts = attempt;
                    last_report_.macro_cutback.last_factor = factor;
                    last_report_.macro_cutback.last_increment = cut_increment;
                    ok = try_macro_step(candidate, cut_increment);
                    if (ok) {
                        trial_increment = cut_increment;
                        last_report_.macro_cutback.succeeded = true;
                        return true;
                    }
                }
                return false;
            };

            bool macro_ok = try_macro_with_cutback(active_predictor);

            // Baseline of the backtracking: the last predictor with which the macro solve
            // succeeded in this step, or a zero law when it does not cover every site.
            auto backtrack_base = success_baseline;
            if (backtrack_base.size() != model_.num_sites() &&
                active_predictor.size() == model_.num_sites()) {
                backtrack_base = active_predictor;
                for (auto& response : backtrack_base) {
                    response.forces.setZero();
                    response.tangent.setZero();
                    response.consistent = true;
                }
            }

            if (!macro_ok && active_predictor.size() == model_.num_sites() &&
                backtrack_base.size() == model_.num_sites() && options_.backtrack.max_cuts > 0) {
                for (int attempt = 1; attempt <= options_.backtrack.max_cuts; ++attempt) {
                    last_report_.backtrack.num_cuts = attempt;
                    last_report_.backtrack.last_factor =
                        std::pow(options_.backtrack.cut_factor, attempt);
                    active_predictor = predictor;
                    for (std::size_t i = 0; i < active_predictor.size(); ++i) {
                        detail::blend(active_predictor[i], backtrack_base[i],
                                      last_report_.backtrack.last_factor);
                    }
                    macro_ok = try_macro_with_cutback(active_predictor);
                    if (macro_ok) {
                        last_report_.backtrack.succeeded = true;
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
                stagger_failed = true;
                break;
            }
            record_attempt_();
            success_baseline = active_predictor;

            const auto micro_t0 = std::chrono::steady_clock::now();
            const double macro_time = macro_solver_->time();
            std::mutex bridge_access;
            executor_.for_each(model_.num_sites(), [&](std::size_t i) {
                current[i] = SectionResponse{};
                current[i].site = model_.site(i);
                try {
                    const auto macro_state = extract_site_(i, bridge_access);
                    if (!local_runtime_.should_solve(i, macro_state)) {
                        current[i] =
                            local_runtime_.inactive_response(i, model_.site(i), macro_state);
                        return;
                    }

                    auto& local_model = *model_.local(i);
                    [[maybe_unused]] auto& guess = guesses[model_.local_index(i)];
                    local_model.restore(local_saves[model_.local_index(i)]);
                    configure_tangent_(local_model);

                    drive_local_(local_model, i, bridge_access);
                    if constexpr (MacroAware<Local>) {
                        local_model.set_macro_state(macro_state);
                    }
                    if constexpr (GuessKeeping<Local>) {
                        if (guess) {
                            local_model.set_guess(std::move(*guess));
                            guess.reset();
                        }
                    }

                    const auto solve_t0 = std::chrono::steady_clock::now();
                    auto result = local_model.solve_step(macro_time);
                    const auto solve_t1 = std::chrono::steady_clock::now();
                    bool converged = true;
                    if constexpr (mat::ConvergenceReport<decltype(result)>) {
                        converged = static_cast<bool>(result.converged);
                    }
                    if constexpr (GuessKeeping<Local>) {
                        if (keep_guesses && converged) {
                            guess.emplace(local_model.guess());
                        }
                    }
                    current[i] = local_model.response(options_.section.width,
                                                      options_.section.height, options_.tangent.h);
                    current[i].site = model_.site(i);
                    refresh_spectrum(current[i]);
                    if (!converged) {
                        current[i].status = ResponseStatus::solve_failed;
                    }
                    local_runtime_.record_solve_attempt(
                        i, std::chrono::duration<double>(solve_t1 - solve_t0).count(), converged);
                } catch (...) {
                    current[i].status = ResponseStatus::solve_failed;
                    local_runtime_.record_solve_attempt(i, 0.0, false);
                }
            });
            detail::share_sites(executor_, std::span{current});
            last_responses_ = current;
            const auto micro_t1 = std::chrono::steady_clock::now();
            last_report_.local_seconds +=
                std::chrono::duration<double>(micro_t1 - micro_t0).count();
            sync_runtime_();

            last_report_.num_failed = 0;
            last_report_.num_regularized = 0;
            last_report_.regularized = false;
            last_report_.failed_sites.clear();
            last_report_.residuals.assign(model_.num_sites(), Residuals{});
            last_report_.spectra.assign(model_.num_sites(), Spectrum{});
            last_report_.force_scales.assign(model_.num_sites(),
                                             std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
            last_report_.row_scales.assign(model_.num_sites(),
                                           std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
            last_report_.column_scales.assign(
                model_.num_sites(), std::array<double, 6>{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}});
            last_report_.worst.force = 0.0;
            last_report_.worst.component = 0.0;
            last_report_.worst.tangent = 0.0;
            last_report_.worst.column = 0.0;
            std::vector<double> next_iteration_force_residuals(
                model_.num_sites(), std::numeric_limits<double>::quiet_NaN());

            const std::vector<SectionState> macro_states = read_sites_();
            for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                const SectionState& macro_state = macro_states[i];
                current[i].strain_ref = macro_state.strain;
                current[i].site.frame = macro_state.site.frame;
                int adaptive_tries = 0;
                double adaptive_alpha = 1.0;
                bool adaptive_applied = false;

                auto update_tangent_metrics = [&]() {
                    if (active_predictor.size() == model_.num_sites()) {
                        last_report_.residuals[i].tangent = tangent_residual_metric_(
                            macro_state, current[i], active_predictor[i],
                            &last_report_.row_scales[i], &last_report_.column_scales[i],
                            &last_report_.residuals[i].column);
                    }
                };
                auto update_force_metrics = [&]() {
                    last_report_.residuals[i].force = force_residual_metric_(
                        macro_state, current[i], &last_report_.force_scales[i],
                        &last_report_.residuals[i].component);
                };

                // Relaxation R ← relax(R, P). The Relaxer receives the 0-based iteration index;
                // Aitken restarts from its initial factor for the indices 0 and 1.
                if (active_predictor.size() == model_.num_sites()) {
                    const auto tangent_before = current[i].tangent;
                    const auto force_before = current[i].forces;
                    site_relaxation_(i).relax(current[i], active_predictor[i], iter);
                    if ((current[i].tangent - tangent_before).norm() > 0.0 ||
                        (current[i].forces - force_before).norm() > 0.0) {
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
                    if ((current[i].tangent - tangent_before).norm() > 0.0 ||
                        (current[i].forces - force_before).norm() > 0.0) {
                        last_report_.relaxed = true;
                    }
                }

                update_force_metrics();

                // Adaptive relaxation, when the force residual of the site grew beyond
                // growth_limit times that of the previous iteration: blend toward P with
                // α = max(min_alpha, cut_factor^k) and keep the attempt with the smallest
                // residual.
                const double prior_residual = i < previous_iteration_force_residuals.size()
                                                  ? previous_iteration_force_residuals[i]
                                                  : std::numeric_limits<double>::quiet_NaN();
                if (options_.adaptive && active_predictor.size() == model_.num_sites() &&
                    iter > 0 && std::isfinite(prior_residual) && prior_residual > 0.0 &&
                    last_report_.residuals[i].force >
                        options_.adaptive->growth_limit * prior_residual) {
                    const AdaptiveRelaxation& adaptive = *options_.adaptive;
                    SectionResponse best = current[i];
                    double best_residual = last_report_.residuals[i].force;
                    const auto once_relaxed = current[i];
                    const auto growth_cap = adaptive.growth_limit * prior_residual;

                    for (int attempt = 1; attempt <= adaptive.max_cuts; ++attempt) {
                        auto trial = once_relaxed;
                        double alpha = std::pow(adaptive.cut_factor, attempt);
                        alpha = std::max(adaptive.min_alpha, alpha);
                        detail::blend(trial, active_predictor[i], alpha);
                        const double trial_residual = force_residual_metric_(macro_state, trial);
                        if (trial_residual < best_residual) {
                            best = trial;
                            best_residual = trial_residual;
                            adaptive_tries = attempt;
                            adaptive_alpha = alpha;
                            adaptive_applied = true;
                            if (trial_residual <= growth_cap) {
                                break;
                            }
                        }
                        if (alpha <= adaptive.min_alpha) {
                            break;
                        }
                    }

                    if (adaptive_applied) {
                        current[i] = best;
                        update_tangent_metrics();
                        update_force_metrics();
                        last_report_.adaptive.applied = true;
                        last_report_.adaptive.num_cuts += adaptive_tries;
                        last_report_.adaptive.alpha =
                            std::min(last_report_.adaptive.alpha, adaptive_alpha);
                    }
                }

                // Regularization and limiters; the residuals are then measured again on the
                // final iterate, which is what the convergence test reads.
                const SectionResponse* tangent_ref = nullptr;
                if (active_predictor.size() == model_.num_sites()) {
                    tangent_ref = &active_predictor[i];
                }
                regularize_tangent_(i, current[i], tangent_ref);
                const SectionResponse* accepted_ref = nullptr;
                if (feedback_.size() == model_.num_sites() && i < feedback_.size()) {
                    accepted_ref = &feedback_[i];
                }
                limit_jump_(current[i], accepted_ref);
                limit_gap_(current[i], macro_state);
                update_tangent_metrics();
                update_force_metrics();

                last_report_.spectra[i].lowest = current[i].spectrum.lowest;
                last_report_.spectra[i].highest = current[i].spectrum.highest;
                last_report_.spectra[i].trace = current[i].spectrum.trace;
                last_report_.spectra[i].num_nonpositive = current[i].spectrum.num_nonpositive;

                count_response_(last_report_, current[i]);

                last_report_.worst.force =
                    std::max(last_report_.worst.force, last_report_.residuals[i].force);
                last_report_.worst.component =
                    std::max(last_report_.worst.component, last_report_.residuals[i].component);
                last_report_.worst.tangent =
                    std::max(last_report_.worst.tangent, last_report_.residuals[i].tangent);
                last_report_.worst.column =
                    std::max(last_report_.worst.column, last_report_.residuals[i].column);

                detail::append_record(last_report_, iter + 1, i, macro_state, current[i],
                                      prior_residual, adaptive_applied, adaptive_tries,
                                      adaptive_alpha, site_relaxation_(i).omega());
                next_iteration_force_residuals[i] = last_report_.residuals[i].force;
            }

            previous_iteration_force_residuals = std::move(next_iteration_force_residuals);

            if (last_report_.num_failed > 0) {
                break;
            }

            predictor = current;

            if (last_report_.num_failed == 0 && detail::is_converged(options_.rtol, last_report_)) {
                accepted = true;
                break;
            }
        }

        // Hybrid regime (Recovery mode Regime::hybrid): advance the macro step with the
        // last accepted feedback, accept it without an exchange that met the tolerance, and
        // report it as such. Returns false when the regime is off, exhausted or its macro step
        // fails; see the function comment.
        auto try_hybrid_observation_window = [&]() -> bool {
            if (options_.recovery.mode != Regime::hybrid) {
                return false;
            }
            if (options_.recovery.max_hybrid_steps &&
                hybrid_window_steps_ >= *options_.recovery.max_hybrid_steps) {
                last_report_.hybrid.reason = "hybrid_max_steps_exhausted";
                return false;
            }

            macro_solver_->restore(macro_checkpoint);
            restore_locals_(local_saves);

            const bool has_feedback = feedback_.size() == model_.num_sites();
            if (has_feedback) {
                inject_or_clear_(feedback_);
                last_report_.feedback = Feedback::last_accepted;
            } else {
                inject_or_clear_({});
                last_report_.feedback = Feedback::cleared;
            }

            // One macro solve to t₁ with the increment of the last iteration, without cutback or
            // backtracking.
            const auto attempt_hybrid_macro = [&]() -> bool {
                const auto macro_t0 = std::chrono::steady_clock::now();
                bool ok = false;
                if constexpr (solve::StepSizeControllable<Solver>) {
                    if (trial_increment > 0.0) {
                        macro_solver_->set_time_step(trial_increment);
                    }
                    if (target_time > start_time) {
                        const auto verdict = macro_solver_->step_until(target_time);
                        ok = verdict != solve::StepVerdict::stop &&
                             macro_solver_->time() >= target_time - 1.0e-12;
                    } else {
                        ok = macro_solver_->step();
                    }
                } else {
                    ok = macro_solver_->step();
                }
                const auto macro_t1 = std::chrono::steady_clock::now();
                last_report_.macro_seconds +=
                    std::chrono::duration<double>(macro_t1 - macro_t0).count();
                record_macro_solve_();
                return ok;
            };

            bool macro_ok = attempt_hybrid_macro();
            bool used_cleared = false;

            if (!macro_ok && options_.recovery.clear_on_failure && has_feedback) {
                used_cleared = true;
                // Last resort: retry the step with every law cleared, so the sites use the macro
                // section law alone. Typical at a load reversal, where the refreshed condensed
                // tangent of a heavily cracked local model is too degraded for the macro Newton
                // solve. Reported as Feedback::cleared; with evolve_locals the local models
                // still advance below, so the coupling can resume at the next step.
                macro_solver_->restore(macro_checkpoint);
                inject_or_clear_({});
                last_report_.feedback = Feedback::cleared;
                last_report_.hybrid.reason = "hybrid_macro_failed_retried_with_cleared_feedback";
                last_report_.hybrid.retried = true;
                macro_ok = attempt_hybrid_macro();
            }

            if (!macro_ok) {
                macro_solver_->restore(macro_checkpoint);
                restore_injection_();
                return false;
            }

            record_attempt_();
            macro_solver_->commit();
            set_trial_mode_(false);

            if (options_.recovery.evolve_locals) {
                // Advance the local models under the committed macro state and refresh the
                // feedback from them (Recovery::evolve_locals), so that the local state does not
                // stay at the last strict step through a run of hybrid steps. This solve resets
                // and recounts CouplingReport::num_failed.
                std::vector<SectionResponse> hybrid_responses;
                int hybrid_failed = 0;
                const auto micro_h0 = std::chrono::steady_clock::now();
                solve_locals_once_(macro_solver_->time(), hybrid_responses, hybrid_failed);
                const auto micro_h1 = std::chrono::steady_clock::now();
                last_report_.local_seconds +=
                    std::chrono::duration<double>(micro_h1 - micro_h0).count();
                last_responses_ = hybrid_responses;
                if (hybrid_failed == 0) {
                    finalize_local_models_(macro_solver_->time(), &hybrid_responses);
                    const std::vector<SectionState> macro_states = read_sites_();
                    for (std::size_t i = 0; i < model_.num_sites(); ++i) {
                        const SectionState& macro_state = macro_states[i];
                        hybrid_responses[i].strain_ref = macro_state.strain;
                        hybrid_responses[i].site.frame = macro_state.site.frame;
                        regularize_tangent_(i, hybrid_responses[i], nullptr);
                    }
                    feedback_ = hybrid_responses;
                    last_report_.feedback = Feedback::current;
                } else {
                    // A local model failed: no local history is committed, every local model
                    // returns to the step start, and the feedback keeps its last value.
                    restore_locals_(local_saves);
                }
            }

            last_report_.converged = true;
            last_report_.rolled_back = true;
            last_report_.hybrid.active = true;
            last_report_.regime = Regime::hybrid;
            last_report_.stop_reason = StopReason::hybrid_done;
            {
                const char* base_reason =
                    last_report_.num_failed > 0
                        ? "micro_solve_failed_advanced_with_last_feedback"
                        : (stagger_failed ? "staggered_macro_failed_advanced_with_"
                                            "last_feedback"
                                          : "max_iterations_advanced_with_last_feedback");
                // One label per field: the retry with cleared feedback is kept in
                // hybrid.retried. num_failed counts the evolve_locals
                // solve when it ran, else the last iteration.
                last_report_.hybrid.reason = base_reason;
                last_report_.hybrid.retried = used_cleared;
            }
            last_report_.replay_status = "deferred_after_two_way_failure";
            last_report_.force_jump = has_feedback ? max_force_gap_(current, feedback_)
                                                   : std::numeric_limits<double>::infinity();
            ++hybrid_window_steps_;
            strict_streak_ = 0;
            last_report_.hybrid.window_steps = hybrid_window_steps_;
            last_report_.hybrid.success_steps = strict_streak_;
            last_report_.return_ready = false;
            sync_runtime_();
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
            restore_locals_(local_saves);
            restore_injection_();
            set_trial_mode_(false);
            last_report_.converged = false;
            last_report_.rolled_back = true;
            last_report_.stop_reason =
                (last_report_.num_failed > 0)
                    ? StopReason::local_failed
                    : (stagger_failed ? StopReason::macro_failed : StopReason::max_iter);
            return false;
        }

        // Largest relative force jump of the accepted iterate from the last accepted feedback
        // (a force measure, not a work), and the strict jump gate on it (Recovery::strict_jump).
        // A rejection by the gate reports stop_reason max_iter.
        const double work_gap = feedback_.empty() ? 0.0 : max_force_gap_(current, feedback_);

        const bool strict_work_gate = options_.recovery.mode == Regime::strict &&
                                      options_.recovery.strict_jump && !feedback_.empty() &&
                                      options_.recovery.jump_rtol > 0.0;
        if (strict_work_gate &&
            (!std::isfinite(work_gap) || work_gap > options_.recovery.jump_rtol)) {
            macro_solver_->restore(macro_checkpoint);
            restore_locals_(local_saves);
            restore_injection_();
            set_trial_mode_(false);
            last_report_.converged = false;
            last_report_.rolled_back = true;
            last_report_.stop_reason = StopReason::max_iter;
            last_report_.hybrid.reason = "strict_two_way_force_jump_rejected";
            last_report_.force_jump = work_gap;
            last_report_.return_ready = false;
            sync_runtime_();
            return false;
        }

        // Strict acceptance: the iterate becomes the law of the next step; the macro solver
        // commits the state it solved with the predictor.
        for (const auto& response : current) {
            model_.bridge().inject(response);
        }

        macro_solver_->commit();
        finalize_local_models_(macro_solver_->time(), &current);
        sync_runtime_();
        feedback_ = current;

        set_trial_mode_(false);
        last_report_.converged = true;
        last_report_.stop_reason = StopReason::converged;
        last_report_.regime = Regime::strict;
        last_report_.feedback = Feedback::current;
        last_report_.hybrid.active = false;
        last_report_.replay_status = "not_needed";
        last_report_.force_jump = work_gap;
        // Return test after hybrid steps. return_ready is reported only; this class does not
        // change regime on it.
        if (hybrid_window_steps_ > 0) {
            const bool stable_force = last_report_.worst.force <= options_.recovery.residual_rtol;
            const bool stable_work = last_report_.force_jump <= options_.recovery.jump_rtol;
            bool finite_tangent = true;
            for (const auto& response : current) {
                finite_tangent = finite_tangent && response.tangent.allFinite();
            }
            if (stable_force && stable_work && finite_tangent) {
                ++strict_streak_;
            } else {
                strict_streak_ = 0;
            }
            last_report_.return_ready = strict_streak_ >= options_.recovery.return_steps;
        } else {
            strict_streak_ = 0;
            last_report_.return_ready = true;
        }
        last_report_.hybrid.window_steps = hybrid_window_steps_;
        last_report_.hybrid.success_steps = strict_streak_;
        ++analysis_steps_;
        return true;
    }

    /// The step of the coupling mode in force, or of the macro solver alone.
    bool take_step_()
    {
        if (!can_couple_()) {
            return step_uncoupled_();
        }

        switch (options_.coupling) {
        case Coupling::one_way:
            return step_one_way_();
        case Coupling::lagged:
            return perform_lagged_feedback_();
        case Coupling::two_way:
            return step_two_way_();
        }

        return false;
    }

public:
    /// Analysis of `model` driven by `macro_solver`, with `options`.
    ///
    /// The options are brought into range once by detail::normalize, and options() returns them
    /// as the analysis runs them. Every site relaxes with its own copy of the relaxation of the
    /// options.
    ///
    /// \param macro_solver  macro analysis engine, not owned; it must outlive the analysis
    ///                      (not checked)
    /// \param model         bridge, sites and local models, moved in
    /// \param options       options of the coupling; AnalysisOptions{} by default
    /// \param executor      executor of the local solves. With a RankExecutor every rank makes the
    ///                      same calls, with the local models of its sites in the model
    /// \throws fall_n::Error of kind usage when a site has no local model on the rank that solves
    ///         it, or has one on another
    Analysis(Solver& macro_solver,
             model_type model,
             const AnalysisOptions& options = {},
             ExecutionPolicy executor = {})
        : model_{std::move(model)},
          macro_solver_{&macro_solver},
          executor_{std::move(executor)},
          options_{detail::normalize(options)},
          relaxation_{detail::make_relaxer(options_.relaxation)}
    {
        check_sites_();
        local_runtime_.resize(model_.num_sites());
        local_runtime_.set_options(options_.runtime);
        local_runtime_.resize(model_.num_sites());
    }

    // Not copyable or movable: the analysis drives one macro solver that it does not own.
    Analysis(const Analysis&) = delete;
    Analysis& operator=(const Analysis&) = delete;
    Analysis(Analysis&&) = delete;
    Analysis& operator=(Analysis&&) = delete;

    /// Options in force, after detail::normalize.
    [[nodiscard]] const AnalysisOptions& options() const noexcept { return options_; }

    /// Bridge, sites and local models.
    [[nodiscard]] model_type& model() noexcept { return model_; }
    /// Bridge, sites and local models, read-only.
    [[nodiscard]] const model_type& model() const noexcept { return model_; }

    /// Report of the last step(), initialize() or restore(). CouplingReport::num_iter holds the
    /// staggered iterations of a two-way step, 1 for the other steps and 0 after initialize()
    /// or restore().
    ///
    /// Read converged together with regime and stop_reason: converged = true with
    /// regime = Regime::hybrid marks a step accepted by the fallback rule without meeting the
    /// exchange tolerance (see the class comment).
    [[nodiscard]] const CouplingReport& report() const noexcept { return last_report_; }

    /// Responses of the last local solve, in site order, as the local models returned them: in a
    /// two-way step those of the last iteration before relaxation, regularization and limiters,
    /// or those of the evolve_locals solve of a hybrid step; after initialize() the initial
    /// responses with e_ref set to the macro strain; empty after a macro-only step.
    [[nodiscard]] const std::vector<SectionResponse>& responses() const noexcept
    {
        return last_responses_;
    }

    /// Name of the relaxation in force ("none", "constant", "aitken"), so that a run log records
    /// which relaxation ran and not only its factor.
    [[nodiscard]] std::string_view relaxation_name() const noexcept { return relaxation_->name(); }

    /// Accepted steps since construction, or since the step count of the restored checkpoint
    /// [-].
    [[nodiscard]] std::size_t num_steps() const noexcept { return analysis_steps_; }

    /// Copies the state of both scales and the responses held.
    ///
    /// \return a valid Checkpoint; see Checkpoint for what it leaves out
    [[nodiscard]] Checkpoint checkpoint() const
    {
        Checkpoint bundle;
        bundle.macro = macro_solver_->checkpoint();
        bundle.locals = save_locals_();
        bundle.responses = last_responses_;
        bundle.accepted = feedback_;
        bundle.num_steps = analysis_steps_;
        bundle.valid = true;
        return bundle;
    }

    /// Puts back a state made by checkpoint().
    ///
    /// It restores the macro solver, every local model that has a checkpoint in the bundle (with
    /// the automatic commit rule), the responses held and num_steps(); injects the accepted
    /// feedback, or clears every site when the bundle has none for every site; turns the trial
    /// mode of the macro solver off and resets the report. A bundle with valid = false is ignored.
    ///
    /// \param bundle  checkpoint of this analysis, or of one with the same sites (not checked)
    void restore(const Checkpoint& bundle)
    {
        if (!bundle.valid) {
            return;
        }

        macro_solver_->restore(bundle.macro);
        restore_locals_(bundle.locals);

        last_responses_ = bundle.responses;
        feedback_ = bundle.accepted;
        analysis_steps_ = bundle.num_steps;
        restore_injection_();
        set_trial_mode_(false);
        last_report_ = CouplingReport{};
        initialize_report_norms_(last_report_, options_.force_norm, options_.tangent_norm);
    }

    /// Writes a restart file at the accepted steps, from which another run of the program goes on
    /// with resume().
    ///
    /// The checkpoints with which a step is undone stay in memory, with the file or without it. The
    /// file holds the state of both scales, the responses held and the state of every site: its
    /// activation, its counters and the scale of its tangent. With a SiteOwning executor each rank
    /// writes the local models of its sites. Set it here and not on the macro solver.
    ///
    /// \code
    /// analysis.initialize();
    /// analysis.set_restart({.path = "frame.ckpt", .every = 5});
    /// \endcode
    ///
    /// \param options  path, and steps between two writes
    /// \throws fall_n::Error of kind usage, on every rank, when the path is empty, or when part of
    ///         the state has no form as bytes, with the name of its type. An XfemLocal has none. The
    ///         laws of a local model that is not built yet, before initialize(), are checked at the
    ///         first write.
    void set_restart(solve::RestartOptions options)
        requires solve::ArchivableCheckpoint<MacroCheckpoint> &&
                 solve::ArchivableCheckpoint<LocalCheckpoint>
    {
        const Checkpoint kept = checkpoint();
        std::string_view unwritable = kept.macro.unwritable_type();
        for (const auto& local : kept.locals) {
            if (unwritable.empty()) {
                unwritable = local.unwritable_type();
            }
        }
        restart_.set(std::move(options), comm_(), unwritable);
    }

    /// Goes on with the run of a restart file (set_restart).
    ///
    /// The program builds the same two models and this analysis, begins the macro solver as in the
    /// run that wrote the file, calls initialize(), which builds the local models, and then resume.
    /// It goes on with step():
    ///
    /// \code
    /// macro.begin_incremental({.count = 200});
    /// analysis.initialize();
    /// analysis.resume("frame.ckpt");
    /// while (analysis.num_steps() < 200 && analysis.step()) {}
    /// \endcode
    ///
    /// The file holds the state and not the options, which are those of this program. The VTK
    /// series of the local models start again, so give the run another directory for them.
    ///
    /// \param path  path given to set_restart in the run that wrote the file
    /// \throws fall_n::Error of kind io, on every rank, when the file cannot be read, was cut, or is
    ///         of another analysis or model, and of kind usage when a local model has not been
    ///         initialized. The state of the analysis is then unspecified.
    void resume(const std::string& path)
        requires solve::ArchivableCheckpoint<MacroCheckpoint> &&
                 solve::ArchivableCheckpoint<LocalCheckpoint>
    {
        Checkpoint kept = checkpoint();
        int num_hybrid = 0;
        int strict_streak = 0;
        std::vector<std::optional<StrainScale>> scales;
        std::vector<bool> has_seed;
        solve::detail::take_restart(path, comm_(), restart_kind, [&](util::ByteReader& in) {
            std::uint64_t num_sites = 0;
            std::uint64_t num_locals = 0;
            in.read(num_sites);
            in.read(num_locals);
            if (num_sites != std::uint64_t{model_.num_sites()} ||
                num_locals != std::uint64_t{kept.locals.size()}) {
                throw Error{ErrorKind::io,
                            std::format("fall_n::fe2::Analysis::resume: the file is of {} sites, "
                                        "{} of them on this rank, and the analysis has {} and {}",
                                        num_sites, num_locals, model_.num_sites(),
                                        kept.locals.size())};
            }
            kept.macro.read(in);
            for (auto& local : kept.locals) {
                local.read(in);
            }
            kept.responses = read_responses_(in);
            kept.accepted = read_responses_(in);
            std::uint64_t num_steps = 0;
            in.read(num_steps);
            kept.num_steps = static_cast<std::size_t>(num_steps);
            in.read(num_hybrid);
            in.read(strict_streak);
            std::uint64_t num_scales = 0;
            in.read(num_scales);
            for (std::uint64_t i = 0; i < num_scales; ++i) {
                bool has_scale = false;
                StrainScale scale;
                in.read(has_scale);
                mat::detail::read_value(in, scale);
                scales.push_back(has_scale ? std::optional{scale} : std::nullopt);
            }
            has_seed = local_runtime_.read(in);
        });
        restore(kept);
        hybrid_window_steps_ = num_hybrid;
        strict_streak_ = strict_streak;
        tangent_scales_ = std::move(scales);
        visit_locals_([&](std::size_t i, Local& local_model) {
            if (has_seed[i]) {
                local_runtime_.take_seed(i, local_model);
            }
        });
    }

    /// Solves every local model once at the current macro state, before the first coupled
    /// step.
    ///
    /// Each local model is driven by the kinematics of its beam and solved at the current macro
    /// time (solve_locals_once_); then, failed or not, it commits its trial state, sets the
    /// automatic commit rule and has its response (with e_ref set to the macro strain) and
    /// checkpoint stored as the accepted seed of its site. Nothing is injected into the macro
    /// model, and num_steps() does not change. The report has stop_reason not_run, or
    /// init_failed when a local model failed.
    ///
    /// \param seed  Seed::predictor (the default): when no local model failed, the responses
    ///              become the accepted feedback, the predictor of the first two-way step and the
    ///              reference of the jump limiter; Seed::none: they do not
    /// \return true when every local solve succeeded
    [[nodiscard]] bool initialize(Seed seed = Seed::predictor)
    {
        last_report_ = CouplingReport{};
        initialize_report_norms_(last_report_, options_.force_norm, options_.tangent_norm);
        last_responses_.clear();
        last_report_.coupling = options_.coupling;
        last_report_.num_iter = 0;
        last_report_.stop_reason = StopReason::not_run;

        std::vector<SectionResponse> responses;
        solve_locals_once_(macro_solver_->time(), responses, last_report_.num_failed);

        const std::vector<SectionState> macro_states = read_sites_();
        for (std::size_t i = 0; i < model_.num_sites(); ++i) {
            responses[i].strain_ref = macro_states[i].strain;
            responses[i].site.frame = macro_states[i].site.frame;
        }
        visit_locals_([&](std::size_t i, Local& local_model) {
            local_model.commit();
            local_model.set_commit_rule(solve::CommitRule::automatic);
            local_runtime_.save_accepted(i, local_model, responses[i], macro_states[i]);
        });

        last_report_.converged = (last_report_.num_failed == 0);
        if (!last_report_.converged) {
            last_report_.stop_reason = StopReason::init_failed;
        }
        if (seed == Seed::predictor && last_report_.converged) {
            feedback_ = responses;
        }
        last_responses_ = responses;
        sync_runtime_();
        return last_report_.converged;
    }

    /// Advances one macro step in the coupling mode AnalysisOptions::coupling.
    ///
    /// Before AnalysisOptions::start_step, or without sites, the macro solver takes the step
    /// alone.
    /// Otherwise the step runs as Coupling::one_way, Coupling::lagged or Coupling::two_way (see
    /// the class comment and step_one_way_, perform_lagged_feedback_ and
    /// step_two_way_). report() describes the outcome.
    ///
    /// \return true when the step was accepted; num_steps() then grows by one. In the two-way
    ///         mode an acceptance in the hybrid regime also returns true.
    /// \throws fall_n::Error of kind io when the restart file of set_restart cannot be written
    /// \throws whatever the macro solver or the bridge throws outside the local solves; exceptions
    ///         of the local solves are caught and reported as failed sites
    bool step()
    {
        const bool accepted = take_step_();
        if (accepted) {
            write_restart_();
        }
        return accepted;
    }
};

/// Deduces the macro solver, the bridge and the local model of an Analysis from its macro solver
/// and its coupled model; the executor is SerialExecutor.
template <class Solver, class Bridge, class Local>
Analysis(Solver&, CoupledModel<Bridge, Local>) -> Analysis<Solver, Bridge, Local>;

/// Deduces the macro solver, the bridge and the local model of an Analysis built with options;
/// the executor is SerialExecutor.
template <class Solver, class Bridge, class Local>
Analysis(Solver&, CoupledModel<Bridge, Local>, AnalysisOptions) -> Analysis<Solver, Bridge, Local>;

/// Deduces the four parameters of an Analysis built with options and an executor.
template <class Solver, class Bridge, class Local, class ExecutionPolicy>
Analysis(Solver&, CoupledModel<Bridge, Local>, AnalysisOptions, ExecutionPolicy)
    -> Analysis<Solver, Bridge, Local, ExecutionPolicy>;

} // namespace fall_n::fe2
