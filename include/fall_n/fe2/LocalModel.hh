// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Compile-time protocol of the local models of the FE² coupling: generic concepts for a
/// local model that is solved step by step, checkpointed, observed, driven by some state and
/// asked for some effective operator; their section specialization LocalModel (end-face
/// kinematics in, a SectionResponse out) with the adapters apply_driving_state and
/// effective_operator [FeyelChaboche2000_FE2]; and the optional capabilities of a local model
/// that fe2::Analysis, fe2::LocalVariant and fe2::ConjugateLocal test (MacroAware,
/// GuessKeeping, TangentSelectable, LayerDriven and the others at the end of the file).

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <variant>

#include <fall_n/solve/Steppable.hh>

namespace fall_n::fe2 {

/// A local model that solves its local problem for the current driving state.
///
/// t.solve_step(time) solves at the macro pseudo-time `time`; the result type is free, and the
/// coupling analysis reads a member `converged` when the result has one.
template <typename T>
concept StepSolvable = requires(T& t, double pseudo_time) {
    { t.solve_step(pseudo_time) };
};

/// A local model with a committed state, a trial state and value checkpoints.
///
/// - commit(): makes the current state (the trial state when there is one) the committed state;
///   the coupling analysis calls it when it accepts a step.
/// - revert(): drops the trial state and the applied driving data, back to the committed state.
/// - finish_step(time): end-of-step hook after that commit, at the macro pseudo-time `time`.
/// - set_commit_rule(rule): with solve::CommitRule::automatic, solve_step commits its own trial
///   state; the two-way iteration sets solve::CommitRule::manual so that every iterate can be
///   discarded.
/// - checkpoint(): value copy of the whole state, of the nested type checkpoint_type.
/// - restore(checkpoint): puts such a copy back.
template <typename T>
concept Transactional =
    requires(T& t,
             solve::CommitRule commit_rule,
             double pseudo_time,
             const typename std::remove_cvref_t<T>::checkpoint_type& checkpoint) {
        { t.commit() };
        { t.revert() };
        { t.finish_step(pseudo_time) };
        { t.set_commit_rule(commit_rule) };
        { t.checkpoint() } -> std::same_as<typename std::remove_cvref_t<T>::checkpoint_type>;
        { t.restore(checkpoint) } -> std::same_as<void>;
    };

/// A local model that names its host: t.element_id() is the index of the macro element that
/// hosts its site.
template <typename T>
concept Hosted = requires(const T& t) {
    { t.element_id() } -> std::convertible_to<std::size_t>;
};

/// A local model that accepts driving data of type Drive through
/// t.apply_driving_state(state), to be used by the next solve_step.
template <typename T, typename Drive>
concept Driven = requires(T& t, const Drive& driving_state) {
    { t.apply_driving_state(driving_state) };
};

/// A local model that returns its effective operator for a request of type Request, through
/// t.effective_operator(request).
template <typename T, typename Request, typename Operator>
concept OperatorProvider = requires(T& t, const Request& request) {
    { t.effective_operator(request) } -> std::convertible_to<Operator>;
};

/// Generic local model whose effective operator is returned for a request of type Request.
template <typename T, typename Drive, typename Request, typename Operator>
concept GenericLocal = StepSolvable<T> && Transactional<T> && Hosted<T> && Driven<T, Drive> &&
                       OperatorProvider<T, Request, Operator>;

} // namespace fall_n::fe2

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SectionKinematics.hh> // SectionKinematics
#include <fall_n/fe2/TangentOptions.hh>
#include <fall_n/fe2/VtkOptions.hh>

namespace fall_n::fe2 {

/// Driving data of a section local model: the kinematics of the two end sections of the host
/// beam element, sampled from the macro displacement.
struct SectionDrive {
    /// Section kinematics at the element end ξ = −1, imposed on face A of the local model.
    SectionKinematics face_a{};
    /// Section kinematics at the element end ξ = +1, imposed on face B of the local model.
    SectionKinematics face_b{};

    /// Lists the fields to be written as bytes (mat::Archivable).
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(face_a, face_b);
    }
};

/// Request for the section response of a local model.
struct SectionRequest {
    /// Section width b [L]; local models that scale or check with the section geometry use it.
    double width{0.0};
    /// Section height [L], used likewise.
    double height{0.0};
    /// Requested finite-difference step h [-]: a perturbed face DOF moves by at least h times the
    /// length of the local model, more when the DOF itself is large.
    double h{1.0e-6};
};

/// A section local model driven by the end-face kinematics: t.drive(face_a, face_b) stores them
/// for the next solve_step.
template <typename T>
concept SectionDriven = requires(T& t, const SectionDrive& driving) {
    { t.drive(driving.face_a, driving.face_b) };
};

/// A section local model that returns its homogenized section law.
///
/// t.tangent(width, height, h) returns the section tangent D (6 × 6), t.resultants(width, height)
/// the section resultants s, and t.response(width, height, h) both with their diagnostics as a
/// SectionResponse, in the component order of SectionState.
template <typename T>
concept ResponseProvider = requires(T& t, const SectionRequest& request) {
    {
        t.tangent(request.width, request.height, request.h)
    } -> std::convertible_to<Eigen::Matrix<double, 6, 6>>;
    {
        t.resultants(request.width, request.height)
    } -> std::convertible_to<Eigen::Vector<double, 6>>;
    {
        t.response(request.width, request.height, request.h)
    } -> std::convertible_to<SectionResponse>;
};

/// Local model of the FE² coupling: the section specialization of the generic local model.
///
/// The driving data are the kinematics of the two end faces of a beam element (SectionDrive),
/// the effective operator is the homogenized section law (SectionResponse), and the local solve
/// stays checkpointable and observable. The coupling analysis takes its local model type
/// through this concept.
template <typename T>
concept LocalModel =
    StepSolvable<T> && Transactional<T> && Hosted<T> && SectionDriven<T> && ResponseProvider<T>;

/// Imposes `driving` on a section local model, as Driven does for generic models.
///
/// \tparam T  model of SectionDriven
/// \param model    local model to drive
/// \param driving  end-face kinematics
template <SectionDriven T>
inline void apply_driving_state(T& model, const SectionDrive& driving)
{
    model.drive(driving.face_a, driving.face_b);
}

/// Section response of a local model for `request`, as OperatorProvider does
/// for generic models.
///
/// \tparam T  model of ResponseProvider
/// \param model    local model to query
/// \param request  section width, height and finite-difference step
/// \return model.response(request.width, request.height, request.h)
template <ResponseProvider T>
[[nodiscard]] inline SectionResponse effective_operator(T& model, const SectionRequest& request)
{
    return model.response(request.width, request.height, request.h);
}

// Optional capabilities of a local model. fe2::Analysis calls a member on the local models that
// model the concept naming it, and fe2::LocalVariant and fe2::ConjugateLocal forward it to the
// model they hold. Each concept tests a mutable lvalue of L; a caller that holds a const model
// passes the const-qualified type.

/// Local model that receives the macro generalized strain and resultants of its site through
/// set_macro_state(state), a SectionState.
///
/// fe2::Analysis passes the macro state before each local solve. XfemLocal and ConjugateLocal
/// model it.
///
/// \tparam L  local model type
template <typename L>
concept MacroAware =
    requires(L& model, const SectionState& state) { model.set_macro_state(state); };

/// Local model whose last solution can be the start of a later solve of the same step.
///
/// guess() returns the solution of the last solve_step(), of a type that the local model chooses,
/// and set_guess(guess) takes such a value as the start of the iterations of the next
/// solve_step(). The next solve_step() uses it once, and a restore() before that drops it. A guess
/// moves where the iterations start and nothing else: the history of the material still evolves
/// from the state in force, and a solve that does not converge from the guess is expected to start
/// over without it, so that a guess never makes a step fail.
///
/// fe2::Analysis carries the guess from one exchange of a two-way step to the next with
/// ExchangeStart::last_exchange. ContinuumLocal, ConjugateLocal and LocalVariant model it.
///
/// \tparam L  local model type
template <typename L>
concept GuessKeeping = requires(L& model) { model.set_guess(model.guess()); };

/// Local model whose route to the section tangent D is chosen through set_tangent_mode(mode),
/// a TangentMode.
///
/// fe2::Analysis sets the mode of the coupling on it. ContinuumLocal and XfemLocal model it.
///
/// \tparam L  local model type
template <typename L>
concept TangentSelectable = requires(L& model, TangentMode mode) { model.set_tangent_mode(mode); };

/// Local model that takes the step rule and tolerances of its finite-difference tangent through
/// set_fd_tangent(options), options of type Options.
///
/// fe2::Analysis passes the FdTangentOptions of the coupling to it. XfemLocal models it.
///
/// \tparam L        local model type
/// \tparam Options  options type, FdTangentOptions for the local models of the library
template <typename L, typename Options = FdTangentOptions>
concept FdTangentSettable = requires(L& model, Options options) { model.set_fd_tangent(options); };

/// Local model driven by the section kinematics at interior stations of its host beam:
/// has_layers() (convertible to bool) says whether it is, stations() (convertible to
/// std::vector<double>) gives the natural coordinates ξ of the stations, and
/// drive_profile(kins) takes the SectionKinematics at them, from face A to face B.
///
/// fe2::Analysis drives such a model with the profile of a ProfileBridge when has_layers() is
/// true, and with the two end sections otherwise. ContinuumLocal models it.
///
/// \tparam L  local model type
template <typename L>
concept LayerDriven = requires(L& model, std::span<const SectionKinematics> kins) {
    { model.has_layers() } -> std::convertible_to<bool>;
    { model.stations() } -> std::convertible_to<std::vector<double>>;
    model.drive_profile(kins);
};

/// Local model that keeps the boundary sample of its last solve, read through last_sample().
///
/// fe2::LocalVariant returns it, and its own sample otherwise. XfemLocal models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept Sampling = requires(L& model) { model.last_sample(); };

/// Local model that says whether it has committed a sample, has_committed_sample().
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept SampleCommitting = requires(L& model) { model.has_committed_sample(); };

/// Local model built on a patch of the macro mesh, read through patch().
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept Patched = requires(L& model) { model.patch(); };

/// Local model that reports the sub-step plan of its last solve through last_transition().
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept TransitionReporting = requires(L& model) { model.last_transition(); };

/// Local model that keeps a record of each crack plane, read through plane_records().
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept PlaneRecording = requires(L& model) { model.plane_records(); };

/// Local model that writes the CSV of the cut-cell volumes of its crack planes through
/// write_cell_volumes(path).
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept VolumeWriting =
    requires(L& model, const std::filesystem::path& path) { model.write_cell_volumes(path); };

/// Local model that counts its active crack planes through num_active_planes().
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept PlaneCounting = requires(L& model) { model.num_active_planes(); };

/// Local model that identifies its latest active crack plane through last_plane_id().
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept PlaneTracking = requires(L& model) { model.last_plane_id(); };

/// Local model that summarizes the cracks of its current trial state through trial_cracks().
///
/// fe2::LocalVariant forwards it, and the committed crack_report() otherwise. ContinuumLocal
/// models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept TrialCrackReporting = requires(L& model) { model.trial_cracks(); };

/// Local model whose VTK series is written under a root directory set through
/// set_output_root(root).
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type
template <typename L>
concept OutputRootSettable =
    requires(L& model, const std::filesystem::path& root) { model.set_output_root(root); };

/// Local model whose VTK output follows a VtkOptions given through set_output(options).
///
/// fe2::LocalVariant forwards it. ContinuumLocal and XfemLocal model it.
///
/// \tparam L  local model type
template <typename L>
concept OutputSettable =
    requires(L& model, const VtkOptions& options) { model.set_output(options); };

} // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Type of the guess of a local model: what guess() returns for a GuessKeeping one, and an empty
/// type for any other.
///
/// \tparam L  local model type
template <typename L>
struct GuessOf {
    /// Stands for a guess that does not exist.
    using type = std::monostate;
};

/// The type that guess() returns.
template <GuessKeeping L>
struct GuessOf<L> {
    /// Value type of the guess.
    using type = std::remove_cvref_t<decltype(std::declval<L&>().guess())>;
};

/// Shorthand of GuessOf.
template <typename L>
using GuessValue = typename GuessOf<L>::type;

} // namespace fall_n::fe2::detail
