// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::XfemLocal, the XFEM patch local model of FE² [FeyelChaboche2000_FE2]: it reduces the
/// end-face kinematics of a macro beam element to one boundary sample, solves an XfemPatch with
/// cohesive crack planes [XFEM_Original_Moes1999] [Wells2001_StrongDiscontinuityCohesive], and
/// returns the homogenized section law, with an optional finite-difference tangent. Also the
/// adaptive sub-step plan of each patch solve (TransitionOptions, Transition, transition_control).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <fall_n/fe2/TangentOptions.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/mat/CrackRecord.hh>
#include <fall_n/fe2/SolveReport.hh>
#include <fall_n/fe2/XfemPatch.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/util/log.hh>

namespace fall_n::fe2 {

/// Policy of the adaptive sub-step plan of a patch solve (transition_control).
///
/// A patch moves its loaded face from the last accepted boundary to the next sample in num_steps
/// sub-steps, each bisected at most max_cuts times. The plan grows with the severity of the
/// control increment, s = max_i |Δq_i| / scale_i (increment_severity), and with the difficulty
/// of the previous solve, between the minima and the maxima below.
struct TransitionOptions {
    /// Adapt the plan; false keeps the base values handed to transition_control.
    bool enabled{false};
    /// Fewest sub-steps [-], at least 1.
    int min_steps{1};
    /// Nominal number of sub-steps [-]; a value ≤ 0 takes the base handed to transition_control.
    int base_steps{2};
    /// Most sub-steps [-].
    int max_steps{8};
    /// Fewest bisections per sub-step [-].
    int min_cuts{4};
    /// Nominal number of bisections [-]; a negative value takes the base handed to
    /// transition_control.
    int base_cuts{6};
    /// Most bisections per sub-step [-].
    int max_cuts{10};
    /// Reference increment of the axial strain ε₀ [-].
    double strain_scale{2.0e-4};
    /// Reference increment of the curvatures κ_y, κ_z [1/L].
    double curvature_scale{2.5e-4};
    /// Reference increment of the shear strains γ_y, γ_z [-].
    double shear_scale{2.0e-4};
    /// Reference increment of the twist rate φ′ [1/L].
    double twist_scale{2.0e-4};
    /// Severity from which the plan grows linearly toward the maxima [-].
    double warn_severity{0.65};
    /// Severity at and above which the plan takes the maxima [-].
    double max_severity{1.50};
    /// Iterations of the previous solve at and above which the plan takes the maxima [-]; a
    /// value ≤ 0 turns the rule off.
    int hard_iter{10};
    /// Retries of a failed solve with more sub-steps, in incremental mode [-]; 0 turns them off.
    int max_rescues{0};
    /// Growth factor g of the sub-step count per retry: retry k uses ⌈n_f g^k⌉ sub-steps, with
    /// n_f those of the failed plan [-]; values below 1 count as 1.
    double rescue_growth{2.0};
};

/// Sub-step plan of one patch solve and the reason for it.
struct Transition {
    /// Sub-steps from the last accepted boundary to the sample of the solve [-].
    int num_steps{1};
    /// Bisections allowed per sub-step [-].
    int max_cuts{0};
    /// Severity of the control increment (increment_severity) [-].
    double severity{0.0};
    /// The plan comes from an enabled policy or from a retry.
    bool adaptive{false};
    /// Rule that fixed the plan: "fixed", "adaptive_base", "previous_local_failure",
    /// "previous_solver_pressure", "critical_control_increment", "warning_control_increment",
    /// "low_increment_fast_path", "nominal_increment" or "failure_rescue_<k>".
    std::string reason{"fixed"};
};

} // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Replaces the lateral drift and the top translation of a boundary sample by a relative
/// translation of the loaded face.
///
/// Sets tip_drift to its x component and top_translation to the whole vector. A translation
/// with a non-finite component leaves the sample unchanged.
///
/// \param boundary                  boundary sample to change
/// \param translation  translation of the loaded face relative to the clamped face,
///                                  patch frame [L]
inline void set_top_translation(SiteSample& boundary, const Eigen::Vector3d& translation) noexcept
{
    if (!translation.allFinite()) {
        return;
    }
    boundary.tip_drift = translation.x();
    boundary.top_translation.x() = translation.x();
    boundary.top_translation.y() = translation.y();
    boundary.top_translation.z() = translation.z();
}

} // namespace fall_n::fe2::detail

namespace fall_n::fe2 {

/// Severity of a control increment: its largest component relative to the reference increments.
///
///   s = max(|Δε₀|/s_ε, |Δκ_y|/s_κ, |Δκ_z|/s_κ, |Δγ_y|/s_γ, |Δγ_z|/s_γ, |Δφ′|/s_φ)
///
/// Each scale is floored at 10⁻¹² so that a zero scale does not divide by zero.
///
/// \param delta   increment Δq of the control (ε₀, κ_y, κ_z, γ_y, γ_z, φ′),
///                [-, 1/L, 1/L, -, -, 1/L]
/// \param policy  reference increments s_ε, s_κ, s_γ, s_φ
/// \return s [-]
[[nodiscard]] inline double increment_severity(const Eigen::Vector<double, 6>& delta,
                                               const TransitionOptions& policy) noexcept
{
    const double strain_scale = std::max(policy.strain_scale, 1.0e-12);
    const double curvature_scale = std::max(policy.curvature_scale, 1.0e-12);
    const double shear_scale = std::max(policy.shear_scale, 1.0e-12);
    const double twist_scale = std::max(policy.twist_scale, 1.0e-12);
    return std::max({std::abs(delta[0]) / strain_scale, std::abs(delta[1]) / curvature_scale,
                     std::abs(delta[2]) / curvature_scale, std::abs(delta[3]) / shear_scale,
                     std::abs(delta[4]) / shear_scale, std::abs(delta[5]) / twist_scale});
}

/// Sub-step plan of the next patch solve.
///
/// With the policy off, the plan is (max(1, base_transition_steps), max(0, base_max_bisections))
/// with reason "fixed". With it on, the bounds are made consistent (min ≤ max, at least one
/// sub-step) and the nominal plan is base_steps and base_cuts, or the bases handed in. Then the
/// first rule that applies sets the plan, with w = max(0, warn_severity) and
/// c = max(w + 10⁻¹², max_severity):
/// 1. the previous solve failed: the maxima;
/// 2. the previous solve took at least hard_iter iterations, or s ≥ c: the maxima;
/// 3. s ≥ w: n = round(n_nom + r (n_max − n_nom)) with r = (s − w)/(c − w), for the sub-steps and
///    the bisections alike;
/// 4. s < 0.25 and the previous solve took at most 3 iterations: the minima, since a quarter of
///    the reference increments after an easy solve needs no extra sub-steps;
/// 5. otherwise the nominal plan.
///
/// \param policy                 adaptive policy
/// \param base_transition_steps  sub-steps of the fixed plan [-]
/// \param base_max_bisections    bisections of the fixed plan [-]
/// \param delta_control          increment Δq of the control vector since the last commit
/// \param prior_num_iter         iterations of the previous patch solve [-]
/// \param prior_failed           the previous patch solve failed
/// \return the plan, its severity and the rule that set it
[[nodiscard]] inline Transition transition_control(const TransitionOptions& policy,
                                                   int base_transition_steps,
                                                   int base_max_bisections,
                                                   const Eigen::Vector<double, 6>& delta_control,
                                                   int prior_num_iter,
                                                   bool prior_failed)
{
    const int base_steps = std::max(1, base_transition_steps);
    const int base_bis = std::max(0, base_max_bisections);
    Transition control{.num_steps = base_steps,
                       .max_cuts = base_bis,
                       .severity = increment_severity(delta_control, policy),
                       .adaptive = policy.enabled,
                       .reason = policy.enabled ? "adaptive_base" : "fixed"};
    if (!policy.enabled) {
        return control;
    }

    const int min_steps = std::clamp(policy.min_steps, 1, std::max(1, policy.max_steps));
    const int max_steps = std::max(min_steps, policy.max_steps);
    const int min_bis = std::clamp(policy.min_cuts, 0, std::max(0, policy.max_cuts));
    const int max_bis = std::max(min_bis, policy.max_cuts);
    const int nominal_steps =
        std::clamp(policy.base_steps > 0 ? policy.base_steps : base_steps, min_steps, max_steps);
    const int nominal_bis =
        std::clamp(policy.base_cuts >= 0 ? policy.base_cuts : base_bis, min_bis, max_bis);
    control.num_steps = nominal_steps;
    control.max_cuts = nominal_bis;

    if (prior_failed) {
        control.num_steps = max_steps;
        control.max_cuts = max_bis;
        control.reason = "previous_local_failure";
        return control;
    }

    const bool solver_pressure = policy.hard_iter > 0 && prior_num_iter >= policy.hard_iter;
    const double warning = std::max(0.0, policy.warn_severity);
    const double critical = std::max(warning + 1.0e-12, policy.max_severity);

    if (solver_pressure || control.severity >= critical) {
        control.num_steps = max_steps;
        control.max_cuts = max_bis;
        control.reason =
            solver_pressure ? "previous_solver_pressure" : "critical_control_increment";
        return control;
    }

    if (control.severity >= warning) {
        const double r = std::clamp((control.severity - warning) / (critical - warning), 0.0, 1.0);
        control.num_steps = std::clamp(
            static_cast<int>(std::lround(nominal_steps + r * (max_steps - nominal_steps))),
            min_steps, max_steps);
        control.max_cuts =
            std::clamp(static_cast<int>(std::lround(nominal_bis + r * (max_bis - nominal_bis))),
                       min_bis, max_bis);
        control.reason = "warning_control_increment";
        return control;
    }

    if (control.severity < 0.25 && prior_num_iter <= 3) {
        control.num_steps = min_steps;
        control.max_cuts = min_bis;
        control.reason = "low_increment_fast_path";
        return control;
    }

    control.reason = "nominal_increment";
    return control;
}

/// XFEM patch local model of one FE² site: one persistent XfemPatch driven by the end-face
/// kinematics of the host macro beam element.
///
/// \warning The XFEM local model of fe2 is experimental in this release and has not been
/// validated against experiments.
///
/// Each solve_step reduces the macro state to one boundary sample. The control vector
/// q = (ε₀, κ_y, κ_z, γ_y, γ_z, φ′) is the macro section strain of set_macro_state when there is
/// one, otherwise the end-face strains interpolated at the fraction crack_z_over_l of the element
/// (face A at 0, face B at 1). The loaded face of the patch receives κ_y, κ_z and the
/// translation u_B − u_A of the two end sections, whose axial component takes the place of ε₀ L.
/// The patch solves its cohesive XFEM problem with the sub-step plan of transition_control (and
/// up to max_rescues retries), and the reaction of the loaded face gives N, M_y, M_z with a
/// diagonal secant tangent (with the default PatchHomogenization::reaction of XfemPatchOptions).
/// response() completes the six-component law. In TangentMode::fd_only, and in
/// TangentMode::checked when the check rejects the secant, the first three columns of D are
/// finite differences; the shear and torsion diagonal of D takes elastic values.
///
/// Known limitations. The patch concrete is linear elastic outside the cohesive cracks, the
/// patch carries no reinforcement (the bars of its VTK output are drawn from the imposed strain),
/// and the macro shear strains and twist rate do not reach the patch boundary.
///
/// The patch is built at the first solve, with the output settings stored so far, and persists.
/// The whole state, the patch included, is checkpointed by value; the checkpoint of the patch at
/// the last commit, which revert() puts back, is shared between the model and its checkpoints.
/// Movable, not copyable.
class XfemLocal {
public:
    /// Value copy of the whole state of the local model.
    struct Checkpoint {
        /// End-face kinematics of the last drive, at ξ = −1.
        SectionKinematics face_a{};
        /// End-face kinematics of the last drive, at ξ = +1.
        SectionKinematics face_b{};
        /// Macro section state of the last set_macro_state.
        SectionState macro_state{};
        /// Boundary sample of the last solve.
        SiteSample trial_sample{};
        /// Boundary sample of the last commit.
        SiteSample committed_sample{};
        /// Section response of the last solve.
        SectionResponse last_response{};
        /// Section response at the last commit.
        SectionResponse committed_response{};
        /// Patch report of the last solve.
        PatchReport last_step{};
        /// Report of the last solve_step.
        SolveReport last_report{};
        /// Crack summary of the last solve.
        mat::CrackReport last_crack_report{};
        /// Material-history ledger including the last solve.
        history::Ledger trial_history{};
        /// Material-history ledger at the last commit.
        history::Ledger committed_history{};
        /// Checkpoint of the patch; empty when the patch was not built.
        std::optional<XfemPatch::checkpoint_type> adapter{};
        /// End-face kinematics at ξ = −1 at the last commit.
        SectionKinematics committed_face_a{};
        /// End-face kinematics at ξ = +1 at the last commit.
        SectionKinematics committed_face_b{};
        /// Macro section state at the last commit.
        SectionState committed_macro{};
        /// Crack summary at the last commit.
        mat::CrackReport committed_cracks{};
        /// Checkpoint of the patch at the last commit, shared with the live model and with the
        /// other checkpoints taken since that commit; null before the first commit and when the
        /// patch was not built.
        std::shared_ptr<const XfemPatch::checkpoint_type> committed_adapter{};
        /// Control vector (ε₀, κ_y, κ_z, 0, 0, 0) of the committed sample.
        Eigen::Vector<double, 6> committed_control{Eigen::Vector<double, 6>::Zero()};
        /// Sub-step plan of the last solve.
        Transition last_transition{};
        /// macro_state holds a state.
        bool has_macro_state{false};
        /// committed_macro holds a state.
        bool has_committed_macro{false};
        /// trial_sample holds a sample.
        bool has_trial_sample{false};
        /// committed_sample holds a sample.
        bool has_committed_sample{false};
        /// trial_history holds the last solve.
        bool has_trial_history{false};
        /// committed_history holds the last commit.
        bool has_commit_history{false};
        /// committed_control holds a control vector.
        bool has_commit_control{false};
        /// Who commits the trial state of a converged solve_step.
        solve::CommitRule commit_rule{solve::CommitRule::automatic};
        /// Finished macro steps (finish_step calls) [-].
        int num_steps{0};
    };

    /// Checkpoint type that the LocalModel concept requires.
    using checkpoint_type = Checkpoint;

    /// Local model of the site hosted by one macro element; the patch is built at the first
    /// solve.
    ///
    /// When patch.site is 0, the host element index is nonzero and neither inferred_crack nor
    /// output.global is set, the site index becomes the host element index.
    ///
    /// \param parent_element_id  index of the host macro element
    /// \param patch              patch geometry, mesh and crack planes
    /// \param options            materials, boundary map, solve and VTK options of the patch
    /// \param transitions        policy of the sub-step plan of every patch solve
    /// \pre patch.length_m is the length of the host element, because the loaded face receives
    ///      the relative translation of the two element ends (not checked)
    XfemLocal(std::size_t parent_element_id,
              PatchSpec patch,
              XfemPatchOptions options = {},
              TransitionOptions transitions = {})
        : parent_element_id_{parent_element_id},
          patch_{std::move(patch)},
          options_{options},
          transitions_{transitions}
    {
        if (patch_.site == 0 && parent_element_id_ != 0 && !patch_.inferred_crack &&
            !patch_.output.global) {
            patch_.site = parent_element_id_;
        }
    }

    /// Moves the patch and the whole state.
    XfemLocal(XfemLocal&&) noexcept = default;
    /// Moves the patch and the whole state.
    XfemLocal& operator=(XfemLocal&&) noexcept = default;
    /// Not copyable: the patch owns PETSc objects.
    XfemLocal(const XfemLocal&) = delete;
    /// Not copyable: the patch owns PETSc objects.
    XfemLocal& operator=(const XfemLocal&) = delete;

    /// Stores the end-face kinematics for the next solve_step and drops the cached
    /// finite-difference tangent.
    ///
    /// \param kin_A  section kinematics at the element end ξ = −1 (face A)
    /// \param kin_B  section kinematics at the element end ξ = +1 (face B)
    void drive(const SectionKinematics& kin_A, const SectionKinematics& kin_B)
    {
        kin_A_ = kin_A;
        kin_B_ = kin_B;
        has_cached_fd_ = false;
    }

    /// Stores the macro section state of the site and drops the cached finite-difference tangent.
    ///
    /// From then on its generalized strain, when finite, is the control vector of the solves,
    /// and its moments and shear enter the boundary sample.
    ///
    /// \param state  macro generalized strain and resultants at the site
    void set_macro_state(const SectionState& state)
    {
        macro_state_ = state;
        has_macro_state_ = true;
        has_cached_fd_ = false;
    }

    /// Sets how response() forms the section tangent D.
    ///
    /// \param mode  condensed (the default) keeps the diagonal secant of the patch; fd_only
    ///              replaces it by finite differences; checked replaces it when the two disagree
    void set_tangent_mode(TangentMode mode) noexcept { tangent_mode_ = mode; }

    /// Route by which response() forms D.
    [[nodiscard]] TangentMode tangent_mode() const noexcept { return tangent_mode_; }

    /// Sets the step rule and the tolerances of the finite-difference tangent.
    ///
    /// \param fd_options  finite-difference options
    void set_fd_tangent(FdTangentOptions fd_options) noexcept { fd_options_ = fd_options; }

    /// Policy of the adaptive sub-step plan, given to the constructor.
    [[nodiscard]] TransitionOptions transitions() const noexcept { return transitions_; }

    /// Sub-step plan of the last solve.
    [[nodiscard]] const Transition& last_transition() const noexcept { return last_transition_; }

    /// Replaces the VTK options of the patch, XfemPatchOptions::vtk (OutputSettable); they are kept
    /// for a patch built later.
    ///
    /// \param vtk  files and arrays of the next writes; interval and axes are not read
    void set_output(const VtkOptions& vtk) noexcept
    {
        options_.vtk = vtk;
        if (adapter_) {
            adapter_->set_output(vtk);
        }
    }

    /// Options of the patch, given to the constructor, with the VTK options of the last set_output.
    [[nodiscard]] const XfemPatchOptions& options() const noexcept { return options_; }

    /// Solves the patch for the current macro state at the pseudo-time `time`.
    ///
    /// 1. Builds the patch if needed; a failure gives converged = false with
    ///    FailureCause::function_domain.
    /// 2. Forms the trial sample from the control vector (make_sample_) and the control increment
    ///    since the committed sample, or the control itself before the first commit. The control
    ///    of a sample keeps ε₀, κ_y, κ_z only, so the shear and twist terms of the severity are 0.
    /// 3. Sets the sub-step plan with transition_control from options.transition_steps,
    ///    options.max_cuts and the iterations and failure of the previous solve.
    /// 4. Imposes the sample (a failure gives FailureCause::function_domain) and solves. When the
    ///    solve fails, options.incremental is set and max_rescues > 0, it restores the state of
    ///    the start of the call and retries with more sub-steps (TransitionOptions::rescue_growth).
    /// 5. Fills the report: FailureCause::newton_diverged on failure, the iterations and residual
    ///    of the patch, and max_displacement = the largest component of the imposed top
    ///    translation, not of the patch solution [L].
    /// 6. Keeps the section response of the patch, appends the sample to the trial material
    ///    history, and takes the crack summary of the patch. When the patch reports no crack, the
    ///    summary counts one crack whenever the curvature damage proxy of the sample is positive.
    /// 7. Commits the trial state when converged and the commit rule is automatic.
    ///
    /// The route is SolveRoute::first_single before the first commit and SolveRoute::full_step
    /// after it.
    ///
    /// \param time  macro pseudo-time [T or -]
    /// \return the report of the solve
    [[nodiscard]] SolveReport solve_step(double time)
    {
        SolveReport result{};
        result.route = has_commit_sample_ ? SolveRoute::full_step : SolveRoute::first_single;
        has_cached_fd_ = false;

        if (!ensure_initialized_()) {
            result.converged = false;
            result.failure = FailureCause::function_domain;
            last_result_ = result;
            return result;
        }

        const auto start_checkpoint = checkpoint();
        trial_sample_ = make_sample_(time);
        has_trial_sample_ = true;
        const auto trial_control = sample_control_vector_(trial_sample_);
        const auto delta_control = has_commit_sample_
                                       ? trial_control - sample_control_vector_(committed_sample_)
                                       : trial_control;
        last_transition_ = transition_control(transitions_, options_.transition_steps,
                                              options_.max_cuts, delta_control, last_step_.num_iter,
                                              !last_result_.converged &&
                                                  last_result_.failure != FailureCause::none);
        adapter_->set_transition(last_transition_.num_steps, last_transition_.max_cuts);
        const bool boundary_ok = adapter_->apply_sample(trial_sample_);
        if (!boundary_ok) {
            result.converged = false;
            result.failure = FailureCause::function_domain;
            last_result_ = result;
            return result;
        }

        auto step = adapter_->solve_sample(trial_sample_);
        if ((!step.converged || step.hard_failure) && options_.incremental &&
            transitions_.max_rescues > 0) {
            const auto prior_transition = last_transition_;
            const int max_steps =
                std::max(1, std::max(transitions_.max_steps, prior_transition.num_steps));
            const int max_bisections =
                std::max(0, std::max(transitions_.max_cuts, prior_transition.max_cuts));
            const double rescue_factor = std::max(1.0, transitions_.rescue_growth);
            const int attempts = std::max(0, transitions_.max_rescues);
            for (int rescue = 1; rescue <= attempts && (!step.converged || step.hard_failure);
                 ++rescue) {
                restore(start_checkpoint);
                if (!ensure_initialized_()) {
                    break;
                }
                trial_sample_ = make_sample_(time);
                has_trial_sample_ = true;
                const int target_steps = static_cast<int>(
                    std::ceil(static_cast<double>(std::max(1, prior_transition.num_steps)) *
                              std::pow(rescue_factor, rescue)));
                last_transition_.num_steps = std::clamp(target_steps, 1, max_steps);
                last_transition_.max_cuts = max_bisections;
                last_transition_.adaptive = true;
                last_transition_.reason = std::format("failure_rescue_{}", rescue);
                adapter_->set_transition(last_transition_.num_steps, last_transition_.max_cuts);
                if (!adapter_->apply_sample(trial_sample_)) {
                    step.converged = false;
                    step.hard_failure = true;
                    step.label = "managed_xfem_failure_rescue_boundary_failed";
                    break;
                }
                step = adapter_->solve_sample(trial_sample_);
            }
        }
        result.converged = step.converged && !step.hard_failure;
        result.failure = result.converged ? FailureCause::none : FailureCause::newton_diverged;
        result.num_iter = static_cast<PetscInt>(std::max(0, step.num_iter));
        result.residual_norm = step.residual_norm;
        result.max_displacement = trial_sample_.top_translation.cwiseAbs().maxCoeff();

        last_step_ = step;
        last_response_ = make_response_(adapter_->response());
        trial_history_ = make_trial_history_(trial_sample_, last_response_);
        has_trial_history_ = true;
        const auto crack_state = adapter_->cracks();
        if (crack_state.report.num_cracks > 0 || crack_state.report.has_history) {
            last_crack_report_ = crack_state.report;
        } else {
            last_crack_report_.num_cracked_points = step.macro_damage > 0.0 ? 1 : 0;
            last_crack_report_.num_cracks = step.macro_damage > 0.0 ? 1 : 0;
            last_crack_report_.has_damage = true;
            last_crack_report_.max_damage_scalar = step.macro_damage;
            last_crack_report_.max_opening = 0.0;
        }

        if (result.converged && commit_rule_ == solve::CommitRule::automatic) {
            commit();
        }
        last_result_ = result;
        return result;
    }

    /// Section law of the last solve, completed to six components.
    ///
    /// Starts from the response of the last solve (rebuilt from the patch when it is not ready).
    /// In TangentMode::fd_only the tangent becomes the finite-difference tangent at the current
    /// control, and the check fields hold the comparison of the diagonal secant with it. In
    /// TangentMode::checked the diagonal secant is compared with that tangent (check_tangent)
    /// and replaced by it when the check rejects it. A finite-difference tangent
    /// is reused while the step count is the same and the control has moved by at most
    /// FdTangentOptions::reuse_rtol. complete_tangent_ then fills the zero axial and
    /// bending diagonal entries and sets the shear and torsion diagonal to elastic values.
    ///
    /// \param width   section width b [L]
    /// \param height  section height h [L]
    /// \param h_pert  smallest finite-difference step of a control component, in its units
    ///                ([-] or [1/L]); ignored unless positive and finite
    /// \return the section resultants s₀ = (N, M_y, M_z, 0, 0, 0), the tangent D and their
    ///         diagnostics
    [[nodiscard]] SectionResponse response(double width, double height, double h_pert = 1.0e-6)
    {
        auto response = last_response_;
        if (response.status == ResponseStatus::not_ready) {
            response = make_response_(adapter_ ? adapter_->response() : HomogenizedResponse{});
        }
        response.requested = tangent_mode_;

        if (tangent_mode_ == TangentMode::fd_only || tangent_mode_ == TangentMode::checked) {
            const auto control = current_control_vector_();
            auto fd = can_reuse_fd_(control) ? cached_fd_response_
                                             : fd_response_(response, control, h_pert);
            if (!can_reuse_fd_(control)) {
                cached_fd_response_ = fd;
                cached_fd_control_ = control;
                cached_fd_step_ = step_count_;
                has_cached_fd_ = true;
            }
            if (tangent_mode_ == TangentMode::fd_only) {
                response.tangent = fd.tangent;
                response.scheme = TangentScheme::adaptive_fd;
                response.condensation.status = CondensationStatus::forced_fd;
                response.check = fd.check;
            } else {
                check_tangent(response, fd.tangent, raised_fd_options_(h_pert));
                if (response.check.status == CheckStatus::rejected) {
                    response.condensation.status = CondensationStatus::rejected;
                    response.tangent = fd.tangent;
                    response.scheme = TangentScheme::adaptive_fd;
                }
            }
            response.perturbation_sizes = fd.perturbation_sizes;
            response.tangent_column_valid = fd.tangent_column_valid;
            response.column_central = fd.column_central;
            response.failed_perturbations = fd.failed_perturbations;
        }
        complete_tangent_(response, width, height);
        return response;
    }

    /// Section tangent D of response(width, height, h_pert), which it evaluates again.
    ///
    /// \param width   section width b [L]
    /// \param height  section height h [L]
    /// \param h_pert  smallest finite-difference step, as in response()
    /// \return D (6 × 6)
    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    tangent(double width, double height, double h_pert = 1.0e-6)
    {
        return response(width, height, h_pert).tangent;
    }

    /// Section resultants s of response(width, height), which it evaluates again.
    ///
    /// \param width   section width b [L]
    /// \param height  section height h [L]
    /// \return s = (N, M_y, M_z, 0, 0, 0) [F, F·L, F·L, F, F, F·L]
    [[nodiscard]] Eigen::Vector<double, 6> resultants(double width, double height)
    {
        return response(width, height).forces;
    }

    /// Makes the current state the committed state: the trial sample, response, material
    /// history and crack summary of the last solve, the control vector of the sample, the
    /// driving data (end-face kinematics and macro state) and a checkpoint of the patch, which
    /// keeps its displacements and cohesive histories.
    void commit()
    {
        committed_sample_ = trial_sample_;
        committed_response_ = last_response_;
        committed_history_ = trial_history_;
        committed_cracks_ = last_crack_report_;
        committed_control_ = sample_control_vector_(committed_sample_);
        committed_face_a_ = kin_A_;
        committed_face_b_ = kin_B_;
        committed_macro_ = macro_state_;
        has_commit_macro_ = has_macro_state_;
        committed_patch_ =
            adapter_ ? std::make_shared<const XfemPatch::checkpoint_type>(adapter_->checkpoint())
                     : nullptr;
        has_commit_sample_ = true;
        has_commit_history_ = has_trial_history_;
        has_commit_control_ = true;
    }

    /// Returns to the committed state, as LocalModel asks: the patch takes its checkpoint of
    /// the last commit back, and the trial sample, response, material history, crack summary
    /// and driving data become those of the commit, so the next solve_step without a new drive
    /// solves the committed sample again. Before the first commit they return to their defaults
    /// and the patch is dropped, to be built again by the next solve. The cached
    /// finite-difference tangent is dropped; the reports and the sub-step plan of the last
    /// solve and the step count stay.
    void revert()
    {
        if (committed_patch_) {
            if (!adapter_) {
                adapter_.emplace(options_);
            }
            adapter_->set_output(options_.vtk);
            adapter_->restore(*committed_patch_);
            adapter_->set_plane_activation(PlaneActivation::on_demand);
            initialized_ = committed_patch_->initialized;
        } else {
            adapter_.reset();
            initialized_ = false;
        }
        kin_A_ = committed_face_a_;
        kin_B_ = committed_face_b_;
        macro_state_ = committed_macro_;
        has_macro_state_ = has_commit_macro_;
        trial_sample_ = committed_sample_;
        has_trial_sample_ = has_commit_sample_;
        last_response_ = committed_response_;
        trial_history_ = committed_history_;
        has_trial_history_ = has_commit_history_;
        last_crack_report_ = committed_cracks_;
        has_cached_fd_ = false;
    }

    /// Closes an accepted macro step: lets the patch activate automatic crack planes from the
    /// strain state of the trial sample (PlaneMode::automatic and hybrid), and advances the step
    /// count. An activation rebuilds the patch with its state carried over, and the checkpoint
    /// of the committed patch is then taken again from the rebuilt one. The time is not used.
    void finish_step(double /*time*/)
    {
        if (adapter_ && has_trial_sample_) {
            const auto builds = adapter_->num_initializations();
            adapter_->activate_planes(trial_sample_);
            if (committed_patch_ && adapter_->num_initializations() != builds) {
                committed_patch_ =
                    std::make_shared<const XfemPatch::checkpoint_type>(adapter_->checkpoint());
            }
        }
        ++step_count_;
    }

    /// Sets who commits the trial state of a converged solve_step.
    ///
    /// \param rule  solve::CommitRule::automatic (the default) commits after each converged
    ///              solve; solve::CommitRule::manual leaves it to the caller
    void set_commit_rule(solve::CommitRule rule) noexcept { commit_rule_ = rule; }

    /// Value copy of the whole state, the patch included.
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return checkpoint_type{
            .face_a = kin_A_,
            .face_b = kin_B_,
            .macro_state = macro_state_,
            .trial_sample = trial_sample_,
            .committed_sample = committed_sample_,
            .last_response = last_response_,
            .committed_response = committed_response_,
            .last_step = last_step_,
            .last_report = last_result_,
            .last_crack_report = last_crack_report_,
            .trial_history = trial_history_,
            .committed_history = committed_history_,
            .adapter = adapter_ ? std::optional<XfemPatch::checkpoint_type>{adapter_->checkpoint()}
                                : std::nullopt,
            .committed_face_a = committed_face_a_,
            .committed_face_b = committed_face_b_,
            .committed_macro = committed_macro_,
            .committed_cracks = committed_cracks_,
            .committed_adapter = committed_patch_,
            .committed_control = committed_control_,
            .last_transition = last_transition_,
            .has_macro_state = has_macro_state_,
            .has_committed_macro = has_commit_macro_,
            .has_trial_sample = has_trial_sample_,
            .has_committed_sample = has_commit_sample_,
            .has_trial_history = has_trial_history_,
            .has_commit_history = has_commit_history_,
            .has_commit_control = has_commit_control_,
            .commit_rule = commit_rule_,
            .num_steps = step_count_};
    }

    /// Puts a checkpoint back.
    ///
    /// With a patch checkpoint, the patch (built if missing) receives the stored output settings
    /// and the checkpoint, with automatic plane activation during the solve kept off. Without
    /// one, the patch is dropped; when the checkpoint still holds a sample, another patch is built
    /// and solved once for the trial sample (or the committed one), from a zero state and with
    /// the outcome discarded, so the material history before that sample is not recovered.
    ///
    /// \param checkpoint  checkpoint taken by checkpoint()
    void restore(const checkpoint_type& checkpoint)
    {
        kin_A_ = checkpoint.face_a;
        kin_B_ = checkpoint.face_b;
        macro_state_ = checkpoint.macro_state;
        trial_sample_ = checkpoint.trial_sample;
        committed_sample_ = checkpoint.committed_sample;
        committed_response_ = checkpoint.committed_response;
        last_response_ = checkpoint.last_response;
        last_step_ = checkpoint.last_step;
        last_result_ = checkpoint.last_report;
        last_crack_report_ = checkpoint.last_crack_report;
        trial_history_ = checkpoint.trial_history;
        committed_history_ = checkpoint.committed_history;
        committed_control_ = checkpoint.committed_control;
        committed_face_a_ = checkpoint.committed_face_a;
        committed_face_b_ = checkpoint.committed_face_b;
        committed_macro_ = checkpoint.committed_macro;
        committed_cracks_ = checkpoint.committed_cracks;
        committed_patch_ = checkpoint.committed_adapter;
        last_transition_ = checkpoint.last_transition;
        has_macro_state_ = checkpoint.has_macro_state;
        has_commit_macro_ = checkpoint.has_committed_macro;
        has_trial_sample_ = checkpoint.has_trial_sample;
        has_commit_sample_ = checkpoint.has_committed_sample;
        has_trial_history_ = checkpoint.has_trial_history;
        has_commit_history_ = checkpoint.has_commit_history;
        has_commit_control_ = checkpoint.has_commit_control;
        commit_rule_ = checkpoint.commit_rule;
        step_count_ = checkpoint.num_steps;
        if (checkpoint.adapter.has_value()) {
            if (!adapter_) {
                adapter_.emplace(options_);
            }
            adapter_->set_output(options_.vtk);
            adapter_->set_plane_activation(PlaneActivation::on_demand);
            adapter_->restore(*checkpoint.adapter);
            adapter_->set_plane_activation(PlaneActivation::on_demand);
            initialized_ = checkpoint.adapter->initialized;
        } else {
            adapter_.reset();
            initialized_ = false;
        }
        has_cached_fd_ = false;
        if (!checkpoint.adapter.has_value() && (has_trial_sample_ || has_commit_sample_) &&
            ensure_initialized_()) {
            const auto& sample = has_trial_sample_ ? trial_sample_ : committed_sample_;
            (void)adapter_->apply_sample(sample);
            (void)adapter_->solve_sample(sample);
        }
    }

    /// Index of the host macro element.
    [[nodiscard]] std::size_t element_id() const noexcept { return parent_element_id_; }

    /// Finished macro steps (finish_step calls) [-].
    [[nodiscard]] int num_steps() const noexcept { return step_count_; }

    /// Crack summary of the last solve (see solve_step for the summary built when the patch
    /// reports no crack).
    [[nodiscard]] mat::CrackReport crack_report() const noexcept { return last_crack_report_; }

    /// Crack-plane sequence of the patch; empty before the patch is built.
    ///
    /// \return a reference valid while the patch lives, or to a static empty list
    [[nodiscard]] const std::vector<PlaneRecord>& plane_records() const noexcept
    {
        static const std::vector<PlaneRecord> empty{};
        return adapter_ ? adapter_->plane_records() : empty;
    }

    /// Writes the crack-plane sequence of the patch as CSV; nothing before the patch is built.
    ///
    /// \param path  path of the CSV file; its parent directory is created
    void write_plane_records(const std::filesystem::path& path) const
    {
        if (adapter_) {
            adapter_->write_plane_records(path);
        }
    }

    /// Writes, as CSV, the volumes on each side of every crack plane in every cut cell of the
    /// patch with their quadrature error; nothing before the patch is built.
    ///
    /// \param path  path of the CSV file; its parent directory is created
    void write_cell_volumes(const std::filesystem::path& path) const
    {
        if (adapter_) {
            adapter_->write_cell_volumes(path);
        }
    }

    /// Number of active crack planes of the patch; 0 before it is built [-].
    [[nodiscard]] std::size_t num_active_planes() const noexcept
    {
        return adapter_ ? adapter_->num_active_planes() : 0;
    }

    /// Identifier of the active crack plane with the highest activation sequence; 0 when there
    /// is none or before the patch is built.
    [[nodiscard]] int last_plane_id() const noexcept
    {
        return adapter_ ? adapter_->last_plane_id() : 0;
    }

    /// Report of the last solve_step.
    [[nodiscard]] const SolveReport& last_report() const noexcept { return last_result_; }

    /// Boundary sample of the last solve, committed or not.
    [[nodiscard]] const SiteSample& last_sample() const noexcept { return trial_sample_; }

    /// Boundary sample of the last commit.
    [[nodiscard]] const SiteSample& committed_sample() const noexcept { return committed_sample_; }

    /// Section response of the last solve, before the completion done by response().
    [[nodiscard]] const SectionResponse& last_response() const noexcept { return last_response_; }

    /// Whether a sample has been committed.
    [[nodiscard]] bool has_committed_sample() const noexcept { return has_commit_sample_; }

    /// Patch specification given at construction; the crack planes that the patch activates
    /// later appear in plane_records(), not here.
    [[nodiscard]] const PatchSpec& patch() const noexcept { return patch_; }

    /// Material-history ledger including the last solve: one section sample per solve,
    /// (ε₀, κ_y, κ_z, 0, 0, 0) with the resultants of the patch.
    [[nodiscard]] const history::Ledger& trial_history() const noexcept { return trial_history_; }

    /// Material-history ledger at the last commit.
    [[nodiscard]] const history::Ledger& committed_history() const noexcept
    {
        return committed_history_;
    }

    /// Sets the output folder of the VTK series of the site and opens its collections.
    ///
    /// The folder is `<output_root>/site_<site>_element_<element>`, both indices zero-padded to
    /// five digits. Four collections are kept there: managed_xfem_mesh, managed_xfem_gauss,
    /// managed_xfem_cracks (the files of all and of visible cracks, both listed at each time) and
    /// managed_xfem_rebar_tubes (the bar lines and tubes, reference and current, all listed at
    /// each time). Opening the collections again drops the snapshots registered before.
    ///
    /// \param output_root  output root directory
    /// \throws std::filesystem::filesystem_error when the folder cannot be created
    void set_output_root(const std::filesystem::path& output_root)
    {
        vtk_output_dir_ =
            output_root / std::format("site_{:05}_element_{:05}", patch_.site, parent_element_id_);
        std::filesystem::create_directories(vtk_output_dir_);
        pvd_mesh_.emplace((vtk_output_dir_ / "managed_xfem_mesh").string());
        pvd_gauss_.emplace((vtk_output_dir_ / "managed_xfem_gauss").string());
        pvd_cracks_.emplace((vtk_output_dir_ / "managed_xfem_cracks").string());
        pvd_rebar_.emplace((vtk_output_dir_ / "managed_xfem_rebar_tubes").string());
        output_configured_ = true;
    }

    /// Writes one VTK snapshot of the patch, registers its files in the collections and
    /// rewrites the .pvd files.
    ///
    /// Builds the patch if needed. Before set_output_root the status is
    /// "managed_xfem_vtk_output_not_configured"; when the patch cannot be built it is
    /// "managed_xfem_model_not_initialized". The step count does not change.
    ///
    /// \param time         time written in the VTK series [T or -]
    /// \param step_count   index that names the files [-]
    /// \param min_opening  a crack record is visible when its opening exceeds this
    ///                               value [L]
    /// \return the report of the snapshot
    [[nodiscard]] VtkReport write_output(double time, int step_count, double min_opening = 0.0)
    {
        VtkReport snapshot{};
        if (!output_configured_) {
            snapshot.status = "managed_xfem_vtk_output_not_configured";
            return snapshot;
        }
        if (!ensure_initialized_()) {
            snapshot.status = "managed_xfem_model_not_initialized";
            return snapshot;
        }

        snapshot = adapter_->write_output(vtk_output_dir_, time, step_count, min_opening);
        if (snapshot.written) {
            if (pvd_mesh_) {
                pvd_mesh_->add(time, snapshot.mesh_path);
            }
            if (pvd_gauss_ && !snapshot.gauss_path.empty()) {
                pvd_gauss_->add(time, snapshot.gauss_path);
            }
            if (pvd_cracks_ && !snapshot.cracks_path.empty()) {
                pvd_cracks_->add(time, snapshot.cracks_path);
            }
            if (pvd_cracks_ && !snapshot.cracks_visible_path.empty()) {
                pvd_cracks_->add(time, snapshot.cracks_visible_path);
            }
            if (pvd_rebar_ && !snapshot.rebar_tubes_path.empty()) {
                pvd_rebar_->add(time, snapshot.rebar_tubes_path);
            }
            if (pvd_rebar_ && !snapshot.rebar_path.empty()) {
                pvd_rebar_->add(time, snapshot.rebar_path);
            }
            if (pvd_rebar_ && !snapshot.current_tubes_path.empty()) {
                pvd_rebar_->add(time, snapshot.current_tubes_path);
            }
            if (pvd_rebar_ && !snapshot.current_rebar_path.empty()) {
                pvd_rebar_->add(time, snapshot.current_rebar_path);
            }
            write_collections_();
        }
        return snapshot;
    }

    /// Rewrites the .pvd files of the collections; a write error is logged as a warning and not
    /// raised.
    void finalize() noexcept { write_collections_(); }

private:
    /// Builds the patch when it is missing or not initialized, with the stored output settings
    /// and with automatic plane activation during the solve off (finish_step activates planes).
    ///
    /// \return whether the patch is ready
    [[nodiscard]] bool ensure_initialized_()
    {
        if (initialized_ && adapter_) {
            return true;
        }
        adapter_.emplace(options_);
        adapter_->set_plane_activation(PlaneActivation::on_demand);
        initialized_ = adapter_->initialize(patch_);
        return initialized_;
    }

    /// Rewrites the .pvd files of the open collections. A failed output write must not
    /// invalidate a converged FE² state, so an exception is logged as a warning and not raised.
    void write_collections_() noexcept
    {
        try {
            if (pvd_mesh_) {
                pvd_mesh_->write();
            }
            if (pvd_gauss_) {
                pvd_gauss_->write();
            }
            if (pvd_cracks_) {
                pvd_cracks_->write();
            }
            if (pvd_rebar_) {
                pvd_rebar_->write();
            }
        } catch (const std::exception& e) {
            warn_unwritten_pvd_(e.what());
        } catch (...) {
            warn_unwritten_pvd_("an exception that is not a std::exception");
        }
    }

    /// Logs that the .pvd collections were not rewritten. It runs in a noexcept writer, so a
    /// failure of the message log itself is dropped.
    static void warn_unwritten_pvd_(const char* reason) noexcept
    {
        try {
            util::warning("fe2::XfemLocal", "the .pvd collections were not rewritten: {}", reason);
        } catch (...) {
        }
    }

    /// Linear interpolation (1 − z) a + z b.
    [[nodiscard]] static double lerp_(double a, double b, double z) noexcept
    {
        return (1.0 - z) * a + z * b;
    }

    /// Boundary sample of the current control vector at the pseudo-time `time`.
    [[nodiscard]] SiteSample make_sample_(double time) const
    {
        return make_control_sample_(time, current_control_vector_());
    }

    /// Control vector q = (ε₀, κ_y, κ_z, γ_y, γ_z, φ′) of the next solve.
    ///
    /// The end-face strains interpolated at z = crack_z_over_l clamped to [0, 1], face A at 0 and
    /// face B at 1; the macro section strain instead when a macro state is set and finite.
    [[nodiscard]] Eigen::Vector<double, 6> current_control_vector_() const
    {
        const double z = std::clamp(patch_.crack_z_over_l, 0.0, 1.0);
        Eigen::Vector<double, 6> control = Eigen::Vector<double, 6>::Zero();
        control[0] = lerp_(kin_A_.eps_0, kin_B_.eps_0, z);
        control[1] = lerp_(kin_A_.kappa_y, kin_B_.kappa_y, z);
        control[2] = lerp_(kin_A_.kappa_z, kin_B_.kappa_z, z);
        control[3] = lerp_(kin_A_.gamma_y, kin_B_.gamma_y, z);
        control[4] = lerp_(kin_A_.gamma_z, kin_B_.gamma_z, z);
        control[5] = lerp_(kin_A_.twist, kin_B_.twist, z);
        if (has_macro_state_ && macro_state_.strain.allFinite()) {
            // In the two-way coupling the macro section strain is the state that the response
            // is injected at, so the finite-difference tangent is centred there. The end faces
            // still give the top translation of the sample.
            control = macro_state_.strain;
        }
        return control;
    }

    /// Boundary sample of a control vector at the pseudo-time `time`.
    ///
    /// Builds a MacroSample with the site, the times, the station
    /// z = crack_z_over_l, the curvatures q₁, q₂, the macro moments and shear magnitude when a
    /// macro state is set, and the damage proxy min(1, max(|κ_y|, |κ_z|) / 0.010), a curvature
    /// ratio that saturates at a fixed reference curvature of 0.010 [1/L]. It converts it with
    /// make_site_sample (axial strain q₀, sample index = step count)
    /// and then replaces tip_drift and top_translation by the relative translation of the end
    /// faces (relative_translation_). The axial component of top_translation is
    /// therefore u_B − u_A along the patch axis, not ε₀ L, and the shear and twist components of
    /// the control are not used.
    ///
    /// \param time     pseudo-time of the sample [T or -]
    /// \param control  control vector q
    /// \return the boundary sample
    [[nodiscard]] SiteSample make_control_sample_(double time,
                                                  const Eigen::Vector<double, 6>& control) const
    {
        const double z = std::clamp(patch_.crack_z_over_l, 0.0, 1.0);
        MacroSample sample{};
        sample.site_index = patch_.site;
        sample.pseudo_time = time;
        sample.physical_time = time;
        sample.z_over_l = z;
        const double axial_strain = control[0];
        sample.curvature_y = control[1];
        sample.curvature_z = control[2];
        if (has_macro_state_) {
            sample.moment_y = macro_state_.forces[1];
            sample.moment_z = macro_state_.forces[2];
            sample.base_shear_mn = std::hypot(macro_state_.forces[3], macro_state_.forces[4]);
        }
        sample.damage_indicator = std::min(
            1.0, std::max(std::abs(sample.curvature_y), std::abs(sample.curvature_z)) / 0.010);
        const auto translation = relative_translation_();
        if (translation.allFinite()) {
            sample.drift_mm = 1000.0 * translation.x();
        }
        auto boundary =
            make_site_sample(sample, patch_, static_cast<std::size_t>(step_count_), axial_strain);
        detail::set_top_translation(boundary, translation);
        return boundary;
    }

    /// Relative translation u_B − u_A of the two end sections of the macro element, in the patch
    /// frame [L].
    ///
    /// Each face translation goes to global components with Rᵀ u_local, and the difference goes
    /// to the patch frame with the axes output.e_x, output.e_y, output.e_z when output.global is
    /// set. Without it the global components are taken as patch components, which holds only
    /// when the patch frame is the global frame. The value is a macro quantity; "local" in the
    /// name refers to the patch frame it is expressed in.
    [[nodiscard]] Eigen::Vector3d relative_translation_() const noexcept
    {
        Eigen::Matrix3d patch_axes = Eigen::Matrix3d::Identity();
        if (patch_.output.global) {
            for (int r = 0; r < 3; ++r) {
                patch_axes(r, 0) = patch_.output.e_x[static_cast<std::size_t>(r)];
                patch_axes(r, 1) = patch_.output.e_y[static_cast<std::size_t>(r)];
                patch_axes(r, 2) = patch_.output.e_z[static_cast<std::size_t>(r)];
            }
        }

        const Eigen::Vector3d u_A_global = kin_A_.R.transpose() * kin_A_.u_local;
        const Eigen::Vector3d u_B_global = kin_B_.R.transpose() * kin_B_.u_local;
        return patch_axes.transpose() * (u_B_global - u_A_global);
    }

    /// Control vector (ε₀, κ_y, κ_z, 0, 0, 0) of a boundary sample.
    [[nodiscard]] static Eigen::Vector<double, 6>
    sample_control_vector_(const SiteSample& sample) noexcept
    {
        Eigen::Vector<double, 6> control = Eigen::Vector<double, 6>::Zero();
        control[0] = sample.axial_strain;
        control[1] = sample.curvature_y;
        control[2] = sample.curvature_z;
        return control;
    }

    /// Finite-difference options with the smallest step raised to h_pert when h_pert is positive
    /// and finite.
    ///
    /// \param h_pert  requested smallest step, in the units of each control component
    [[nodiscard]] FdTangentOptions raised_fd_options_(double h_pert) const noexcept
    {
        auto fd_options = fd_options_;
        if (h_pert > 0.0 && std::isfinite(h_pert)) {
            fd_options.min_h = std::max(fd_options.min_h, h_pert);
        }
        return fd_options;
    }

    /// Solves the patch for a perturbed control vector and returns its section response.
    ///
    /// Overwrites the macro strain (when a macro state is set) and the trial sample with the
    /// perturbed state and advances the patch, so the caller restores a checkpoint afterwards.
    ///
    /// \param time     pseudo-time of the sample [T or -]
    /// \param control  perturbed control vector q
    /// \return the response; ResponseStatus::solve_failed when the patch cannot be built, the
    ///         sample cannot be imposed or the solve fails
    [[nodiscard]] SectionResponse perturbed_response_(double time,
                                                      const Eigen::Vector<double, 6>& control)
    {
        SectionResponse response{};
        if (has_macro_state_) {
            macro_state_.strain = control;
        }
        trial_sample_ = make_control_sample_(time, control);
        has_trial_sample_ = true;
        if (!ensure_initialized_() || !adapter_->apply_sample(trial_sample_)) {
            response.status = ResponseStatus::solve_failed;
            return response;
        }
        const auto step = adapter_->solve_sample(trial_sample_);
        response = make_response_(adapter_->response());
        if (!step.converged || step.hard_failure) {
            response.status = ResponseStatus::solve_failed;
        }
        return response;
    }

    /// Whether the cached finite-difference tangent applies to `control`: it exists, it was
    /// computed at the same step count, and ‖q − q_c‖ / max(1, ‖q_c‖, ‖q‖) ≤ reuse_rtol.
    ///
    /// \param control  control vector q of the request
    [[nodiscard]] bool can_reuse_fd_(const Eigen::Vector<double, 6>& control) const noexcept
    {
        if (!has_cached_fd_) {
            return false;
        }
        if (cached_fd_step_ != step_count_) {
            return false;
        }
        const auto fd_options = raised_fd_options_(0.0);
        const double denom = std::max({1.0, cached_fd_control_.norm(), control.norm()});
        const double gap = (control - cached_fd_control_).norm() / denom;
        return gap <= fd_options.reuse_rtol;
    }

    /// Finite-difference section tangent at the control q₀.
    ///
    /// Forward or central differences [NocedalWright2006_NumericalOptimization]. For j = 0, 1, 2
    /// (ε₀, κ_y, κ_z) and the step h_j of select_fd_step, each perturbed solve starts from the
    /// checkpoint of the call:
    ///   D_{:,j} = (s(q₀ + h_j u_j) − s₀) / h_j, or (s(q₀ + h_j u_j) − s(q₀ − h_j u_j)) / (2h_j)
    /// with FdScheme::central when the minus solve converges. A failed plus solve leaves the
    /// column zero and counts a failed perturbation. The state of the call is restored at the
    /// end. The column of ε₀ comes out zero whenever the end-face translation is finite, because
    /// make_control_sample_ sets the axial translation of the loaded face from it and not
    /// from ε₀. check_tangent then compares the tangent of `base` with the finite-difference
    /// tangent under the tolerances of the options, and the verdict goes to the check fields of
    /// the result.
    ///
    /// \param base    response at q₀, whose forces are s₀ and whose tangent is checked
    /// \param q0      control vector q₀
    /// \param h_pert  smallest step, as in raised_fd_options_
    /// \return base with the finite-difference tangent, its steps, the column flags and the
    ///         verdict of the check of the tangent of base
    [[nodiscard]] SectionResponse
    fd_response_(const SectionResponse& base, const Eigen::Vector<double, 6>& q0, double h_pert)
    {
        auto fd = base;
        fd.tangent.setZero();
        fd.scheme = TangentScheme::adaptive_fd;
        fd.requested = tangent_mode_;
        fd.condensation.status = CondensationStatus::forced_fd;

        const auto fd_options = raised_fd_options_(h_pert);
        const auto perturbations = select_fd_step(q0, fd_options);
        fd.perturbation_sizes = perturbations;

        const auto base_checkpoint = checkpoint();
        const double time =
            has_trial_sample_ ? trial_sample_.physical_time : static_cast<double>(step_count_);
        const auto f0 = base.forces;

        // The boundary map of the patch carries the axial strain and the two curvatures only,
        // so only those columns are differenced. The shear and twist columns stay zero and
        // complete_tangent_ sets their diagonal.
        constexpr int n_columns = 3;
        for (int j = 0; j < n_columns; ++j) {
            const double h = perturbations[static_cast<std::size_t>(j)];
            Eigen::Vector<double, 6> qp = q0;
            qp[j] += h;

            restore(base_checkpoint);
            const auto plus = perturbed_response_(time, qp);
            if (plus.status == ResponseStatus::solve_failed) {
                ++fd.failed_perturbations;
                continue;
            }

            bool used_central = false;
            Eigen::Vector<double, 6> column = (plus.forces - f0) / h;
            if (fd_options.scheme == FdScheme::central) {
                Eigen::Vector<double, 6> qm = q0;
                qm[j] -= h;
                restore(base_checkpoint);
                const auto minus = perturbed_response_(time, qm);
                if (minus.status != ResponseStatus::solve_failed) {
                    column = (plus.forces - minus.forces) / (2.0 * h);
                    used_central = true;
                }
            }

            fd.tangent.col(j) = column;
            fd.tangent_column_valid[static_cast<std::size_t>(j)] = true;
            fd.column_central[static_cast<std::size_t>(j)] = used_central;
        }

        restore(base_checkpoint);
        auto checked = base;
        check_tangent(checked, fd.tangent, fd_options);
        fd.check = checked.check;
        refresh_spectrum(fd);
        return fd;
    }

    /// SectionResponse of a patch response: its first six resultants, reference strains and
    /// tangent entries (three of each from XfemPatch), the rest zero.
    ///
    /// The site is the host element with section point 0, the status ResponseStatus::ok when the
    /// patch converged and not_ready otherwise, the homogenization a reaction, the tangent
    /// scheme unknown, and the response is marked consistent.
    ///
    /// \param up  response of the patch
    [[nodiscard]] SectionResponse make_response_(const HomogenizedResponse& up) const
    {
        SectionResponse response{};
        response.site.element_id = parent_element_id_;
        response.site.section_point = 0;
        response.status = up.converged ? ResponseStatus::ok : ResponseStatus::not_ready;
        response.homogenization = Homogenization::reaction;
        response.scheme = TangentScheme::unknown;
        response.condensation.status = CondensationStatus::not_attempted;
        response.consistent = true;

        const auto copy_vec = [](const Eigen::VectorXd& src, Eigen::Vector<double, 6>& dst) {
            const auto n = std::min<std::size_t>(6, static_cast<std::size_t>(src.size()));
            for (std::size_t i = 0; i < n; ++i) {
                dst[static_cast<Eigen::Index>(i)] = src[static_cast<Eigen::Index>(i)];
            }
        };
        copy_vec(up.resultants, response.forces);
        copy_vec(up.strain_ref, response.strain_ref);

        const auto rows = std::min<std::size_t>(6, static_cast<std::size_t>(up.tangent.rows()));
        const auto cols = std::min<std::size_t>(6, static_cast<std::size_t>(up.tangent.cols()));
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                response.tangent(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                    up.tangent(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }
        refresh_spectrum(response);
        return response;
    }

    /// Committed material-history ledger extended with one section sample of the last solve.
    ///
    /// A ledger without samples gets direction down, seeding seed_replay and its source and
    /// target labels. The sample pairs ε̄ = (ε₀, κ_y, κ_z, 0, 0, 0) with the forces of the
    /// response. Its key takes the host element, the section point of the response, the role
    /// section, site_index = patch.site, and xi = z = z_over_l of the sample with y = 0. The key
    /// documents xi as ξ ∈ [−1, 1], z as a section coordinate [L] and site_index as a point index
    /// within the site, so these three entries do not follow its definitions.
    ///
    /// \param sample    boundary sample of the solve
    /// \param response  section response of the solve
    /// \return the extended copy
    [[nodiscard]] history::Ledger make_trial_history_(const SiteSample& sample,
                                                      const SectionResponse& response) const
    {
        history::Ledger packet = committed_history_;
        if (packet.samples.empty()) {
            packet.direction = history::Direction::down;
            packet.seeding = history::Seeding::seed_replay;
            packet.source = "macro_structural_section_state";
            packet.target = "managed_xfem_local_section_state";
        }

        history::Key key{};
        key.site.element_id = parent_element_id_;
        key.site.section_point = response.site.section_point;
        key.role = history::Role::section;
        key.site_index = patch_.site;
        key.xi = sample.z_over_l;
        key.y = 0.0;
        key.z = sample.z_over_l;

        Eigen::VectorXd eta(6);
        eta << sample.axial_strain, sample.curvature_y, sample.curvature_z, 0.0, 0.0, 0.0;
        Eigen::VectorXd q(6);
        for (int i = 0; i < 6; ++i) {
            q[i] = response.forces[i];
        }
        packet.samples.push_back(history::make_section(key, std::move(eta), std::move(q),
                                                       sample.time, sample.physical_time));
        return packet;
    }

    /// Completes the section tangent with elastic values of a b × h rectangle.
    ///
    /// With E and ν of the patch concrete, G = E / (2(1 + ν)), A = b h, I_y = h b³/12,
    /// I_z = b h³/12 and the shear factor κ_s = 5/6 of a rectangle: the diagonal entries (0, 0),
    /// (1, 1), (2, 2) keep a nonzero value and otherwise take E A, E I_y, E I_z, while (3, 3) and
    /// (4, 4) are set to κ_s G A and (5, 5) to G (I_y + I_z) whatever they held. Off-diagonal
    /// entries are not touched. Deviation from the torsion of a rectangle: the polar moment
    /// I_y + I_z stands in for the Saint-Venant torsion constant, which is smaller.
    ///
    /// \param response  response whose tangent is completed
    /// \param width     section width b [L]
    /// \param height    section height h [L]
    void complete_tangent_(SectionResponse& response, double width, double height) const
    {
        const double E = options_.elastic_modulus;
        const double nu = options_.nu;
        const double G = E / (2.0 * (1.0 + nu));
        const double area = width * height;
        constexpr double kappa_s = 5.0 / 6.0;
        const double Iy = height * width * width * width / 12.0;
        const double Iz = width * height * height * height / 12.0;
        response.tangent(0, 0) = response.tangent(0, 0) != 0.0 ? response.tangent(0, 0) : E * area;
        response.tangent(1, 1) = response.tangent(1, 1) != 0.0 ? response.tangent(1, 1) : E * Iy;
        response.tangent(2, 2) = response.tangent(2, 2) != 0.0 ? response.tangent(2, 2) : E * Iz;
        response.tangent(3, 3) = kappa_s * G * area;
        response.tangent(4, 4) = kappa_s * G * area;
        response.tangent(5, 5) = G * (Iy + Iz);
        refresh_spectrum(response);
    }

    std::size_t parent_element_id_{0};   ///< index of the host macro element
    PatchSpec patch_{};                  ///< patch specification given at construction
    XfemPatchOptions options_{};         ///< materials, boundary map and solve options of the patch
    std::optional<XfemPatch> adapter_{}; ///< the patch, built at the first solve
    SectionKinematics kin_A_{};          ///< end-face kinematics at ξ = −1 of the last drive
    SectionKinematics kin_B_{};          ///< end-face kinematics at ξ = +1 of the last drive
    SectionState macro_state_{};         ///< macro section state of the last set_macro_state
    SiteSample trial_sample_{};          ///< boundary sample of the last solve
    SiteSample committed_sample_{};      ///< boundary sample of the last commit
    SectionResponse last_response_{};    ///< section response of the last solve
    SectionResponse committed_response_{}; ///< section response at the last commit
    SectionKinematics committed_face_a_{}; ///< end-face kinematics at ξ = −1 at the last commit
    SectionKinematics committed_face_b_{}; ///< end-face kinematics at ξ = +1 at the last commit
    SectionState committed_macro_{};       ///< macro section state at the last commit
    bool has_commit_macro_{false};         ///< committed_macro_ holds a state
    mat::CrackReport committed_cracks_{};  ///< crack summary at the last commit
    /// Checkpoint of the patch at the last commit; null before the first commit.
    std::shared_ptr<const XfemPatch::checkpoint_type> committed_patch_{};
    PatchReport last_step_{};              ///< patch report of the last solve
    SolveReport last_result_{};            ///< report of the last solve_step
    mat::CrackReport last_crack_report_{}; ///< crack summary of the last solve
    bool initialized_{false};              ///< the patch is built and initialized
    bool has_macro_state_{false};          ///< macro_state_ holds a state
    bool has_trial_sample_{false};         ///< trial_sample_ holds a sample
    bool has_commit_sample_{false};        ///< committed_sample_ holds a sample
    bool has_trial_history_{false};        ///< the trial ledger holds the last solve
    bool has_commit_history_{false};       ///< the committed ledger holds the last commit
    /// Who commits the trial state of a converged solve_step.
    solve::CommitRule commit_rule_{solve::CommitRule::automatic};
    /// Route by which response() forms D; condensed keeps the diagonal secant of the patch.
    TangentMode tangent_mode_{TangentMode::condensed};
    FdTangentOptions fd_options_{}; ///< step rule and tolerances of the finite differences
    /// Control vector at which the cached finite-difference tangent was computed.
    Eigen::Vector<double, 6> cached_fd_control_{Eigen::Vector<double, 6>::Zero()};
    /// Control vector (ε₀, κ_y, κ_z, 0, 0, 0) of the committed sample.
    Eigen::Vector<double, 6> committed_control_{Eigen::Vector<double, 6>::Zero()};
    SectionResponse cached_fd_response_{}; ///< cached finite-difference response
    int cached_fd_step_{-1};              ///< step count at which the cache was filled; −1 for none
    bool has_cached_fd_{false};           ///< the cache is valid
    history::Ledger trial_history_{};     ///< ledger including the last solve
    history::Ledger committed_history_{}; ///< ledger at the last commit
    TransitionOptions transitions_{};     ///< policy of the sub-step plan
    Transition last_transition_{};        ///< sub-step plan of the last solve
    int step_count_{0};                   ///< finished macro steps (finish_step calls) [-]
    bool has_commit_control_{false};      ///< committed_control_ holds a control vector
    bool output_configured_{false};       ///< set_output_root has opened the collections
    std::filesystem::path vtk_output_dir_{};         ///< output folder of the site
    std::optional<io::vtk::PvdWriter> pvd_mesh_{};   ///< collection of the mesh files
    std::optional<io::vtk::PvdWriter> pvd_gauss_{};  ///< collection of the point files
    std::optional<io::vtk::PvdWriter> pvd_cracks_{}; ///< collection of the crack files
    std::optional<io::vtk::PvdWriter> pvd_rebar_{};  ///< collection of the bar files
};

// XfemLocal models the local-model protocol of the coupling analysis.
static_assert(LocalModel<XfemLocal>);

// The optional capabilities that fe2::Analysis and fe2::LocalVariant call on XfemLocal.
static_assert(MacroAware<XfemLocal> && TangentSelectable<XfemLocal> &&
              FdTangentSettable<XfemLocal>);
static_assert(Sampling<const XfemLocal> && SampleCommitting<const XfemLocal> &&
              Patched<const XfemLocal> && TransitionReporting<const XfemLocal>);
static_assert(PlaneRecording<const XfemLocal> && VolumeWriting<const XfemLocal> &&
              PlaneCounting<const XfemLocal> && PlaneTracking<const XfemLocal>);
static_assert(OutputRootSettable<XfemLocal> && OutputSettable<XfemLocal>);

} // namespace fall_n::fe2
