#pragma once

/// \file
/// Compile-time protocol of the local models of the FE² coupling: generic concepts for a
/// subscale model that is solved step by step, checkpointed, observed, driven by some state and
/// asked for some effective operator; their section specialization LocalModel (end-face
/// kinematics in, a SectionResponse out) with the adapters apply_driving_state and
/// effective_operator [FeyelChaboche2000_FE2]; and the optional capabilities of a local model
/// that fe2::Analysis, fe2::LocalVariant and fe2::ConjugateLocal test (MacroAware,
/// TangentSelectable, LayerDriven and the others at the end of the file).

#include <concepts>
#include <cstddef>
#include <type_traits>

#include <fall_n/fe2/detail/taxonomy.hh>
#include <fall_n/solve/Steppable.hh>

namespace fall_n::fe2 {

/// A subscale model that solves its local problem for the current driving state.
///
/// t.solve_step(time) solves at the macro pseudo-time `time`; the result type is free, and the
/// coupling analysis reads a member `converged` when the result has one.
template <typename T>
concept StepSolvableSubscaleModel = requires(T& t, double pseudo_time)
{
    { t.solve_step(pseudo_time) };
};

/// A subscale model with a committed state, a trial state and value checkpoints.
///
/// - commit(): makes the current state (the trial state when there is one) the committed state.
/// - revert(): drops the trial state and the applied driving data, back to the committed state.
/// - commit_trial_state(): commits the trial state of the last solve; the coupling analysis calls
///   it when it accepts a step.
/// - finish_step(time): end-of-step hook after that commit, at the macro pseudo-time `time`.
/// - set_commit_rule(rule): with solve::CommitRule::automatic, solve_step commits its own trial
///   state; the two-way iteration sets solve::CommitRule::manual so that every iterate can be
///   discarded.
/// - checkpoint(): value copy of the whole state, of the nested type checkpoint_type.
/// - restore(checkpoint): puts such a copy back.
template <typename T>
concept CheckpointableSubscaleModel = requires(
    T& t,
    solve::CommitRule commit_rule,
    double pseudo_time,
    const typename std::remove_cvref_t<T>::checkpoint_type& checkpoint)
{
    { t.commit() };
    { t.revert() };
    { t.commit_trial_state() };
    { t.finish_step(pseudo_time) };
    { t.set_commit_rule(commit_rule) };
    { t.checkpoint() }
        -> std::same_as<typename std::remove_cvref_t<T>::checkpoint_type>;
    { t.restore(checkpoint) } -> std::same_as<void>;
};

/// A subscale model that names its host: t.element_id() is the index of the macro element that
/// hosts its site.
template <typename T>
concept ObservableSubscaleModel = requires(const T& t)
{
    { t.element_id() } -> std::convertible_to<std::size_t>;
};

/// A subscale model whose instances describe themselves with a LocalModelTaxonomy through a
/// const member local_model_taxonomy().
///
/// describe_subscale_model_taxonomy reads it first.
///
/// \tparam T  local model type; cv-qualifiers and references are removed
template <typename T>
concept InstanceTaxonomy = requires(const std::remove_cvref_t<T>& t) {
    { t.local_model_taxonomy() } -> std::same_as<LocalModelTaxonomy>;
};

/// A subscale model type that describes itself with a LocalModelTaxonomy through a static
/// member function local_model_taxonomy(), without an instance.
///
/// describe_subscale_model_taxonomy<T>() requires it.
///
/// \tparam T  local model type; cv-qualifiers and references are removed
template <typename T>
concept TypeTaxonomy = requires {
    { std::remove_cvref_t<T>::local_model_taxonomy() } -> std::same_as<LocalModelTaxonomy>;
};

/// A subscale model that describes itself with a LocalModelTaxonomy, through a const member or a
/// static member function local_model_taxonomy().
template <typename T>
concept TaxonomyAwareSubscaleModel = InstanceTaxonomy<T> || TypeTaxonomy<T>;

/// Taxonomy of `model`: its member descriptor, else its static descriptor, else a
/// default-constructed LocalModelTaxonomy.
///
/// \tparam T  any local model type
/// \param model  model to describe
/// \return the descriptor of the model
template <typename T>
[[nodiscard]] constexpr LocalModelTaxonomy
describe_subscale_model_taxonomy(
    const std::remove_cvref_t<T>& model) noexcept
{
    if constexpr (InstanceTaxonomy<T>) {
        return model.local_model_taxonomy();
    } else if constexpr (TypeTaxonomy<T>) {
        return std::remove_cvref_t<T>::local_model_taxonomy();
    } else {
        return {};
    }
}

/// Static taxonomy of the type T, without an instance.
///
/// \tparam T  local model type with a static local_model_taxonomy()
/// \return the descriptor of the type
template <typename T>
    requires TypeTaxonomy<T>
[[nodiscard]] constexpr LocalModelTaxonomy
describe_subscale_model_taxonomy() noexcept
{
    return std::remove_cvref_t<T>::local_model_taxonomy();
}

/// A subscale model that accepts driving data of type DrivingStateT through
/// t.apply_driving_state(state), to be used by the next solve_step.
template <typename T, typename DrivingStateT>
concept DrivenSubscaleModel = requires(T& t, const DrivingStateT& driving_state)
{
    { t.apply_driving_state(driving_state) };
};

/// A subscale model that returns its effective operator, of a type convertible to
/// EffectiveOperatorT, through t.effective_operator().
template <typename T, typename EffectiveOperatorT>
concept EffectiveOperatorProvider = requires(T& t)
{
    { t.effective_operator() } -> std::convertible_to<EffectiveOperatorT>;
};

/// A subscale model that returns its effective operator for a request of type RequestT, through
/// t.effective_operator(request).
template <typename T, typename RequestT, typename EffectiveOperatorT>
concept RequestedEffectiveOperatorProvider = requires(
    T& t, const RequestT& request)
{
    { t.effective_operator(request) } -> std::convertible_to<EffectiveOperatorT>;
};

/// Generic subscale model: solved by steps, checkpointable, observable, driven by DrivingStateT
/// and returning an EffectiveOperatorT without a request.
template <typename T,
          typename DrivingStateT,
          typename EffectiveOperatorT>
concept SubscaleModel =
    StepSolvableSubscaleModel<T> &&
    CheckpointableSubscaleModel<T> &&
    ObservableSubscaleModel<T> &&
    DrivenSubscaleModel<T, DrivingStateT> &&
    EffectiveOperatorProvider<T, EffectiveOperatorT>;

/// Generic subscale model whose effective operator is returned for a request of type RequestT.
template <typename T,
          typename DrivingStateT,
          typename RequestT,
          typename EffectiveOperatorT>
concept RequestedSubscaleModel =
    StepSolvableSubscaleModel<T> &&
    CheckpointableSubscaleModel<T> &&
    ObservableSubscaleModel<T> &&
    DrivenSubscaleModel<T, DrivingStateT> &&
    RequestedEffectiveOperatorProvider<T, RequestT, EffectiveOperatorT>;

}  // namespace fall_n::fe2

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SectionKinematics.hh>   // SectionKinematics
#include <fall_n/fe2/TangentOptions.hh>
#include <fall_n/io/vtk/OutputOptions.hh>

namespace fall_n::fe2 {

/// Driving data of a section local model: the kinematics of the two end sections of the host
/// beam element, sampled from the macro displacement.
struct SectionDrive {
    /// Section kinematics at the element end ξ = −1, imposed on face A of the local model.
    SectionKinematics face_a{};
    /// Section kinematics at the element end ξ = +1, imposed on face B of the local model.
    SectionKinematics face_b{};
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
concept SectionDrivenSubscaleModel = requires(
    T& t,
    const SectionDrive& driving)
{
    { t.drive(driving.face_a, driving.face_b) };
};

/// A section local model that returns its homogenized section law.
///
/// t.tangent(width, height, h) returns the section tangent D (6 × 6), t.resultants(width, height)
/// the section resultants s, and t.response(width, height, h) both with their diagnostics as a
/// SectionResponse, in the component order of SectionState.
template <typename T>
concept SectionEffectiveOperatorProvider = requires(
    T& t,
    const SectionRequest& request)
{
    { t.tangent(
          request.width, request.height, request.h) }
        -> std::convertible_to<Eigen::Matrix<double, 6, 6>>;
    { t.resultants(request.width, request.height) }
        -> std::convertible_to<Eigen::Vector<double, 6>>;
    { t.response(
          request.width, request.height, request.h) }
        -> std::convertible_to<SectionResponse>;
};

/// Local model of the FE² coupling: the section specialization of the generic subscale model.
///
/// The driving data are the kinematics of the two end faces of a beam element (SectionDrive),
/// the effective operator is the homogenized section law (SectionResponse), and the local solve
/// stays checkpointable and observable. The coupling analysis takes its local model type
/// through this concept.
template <typename T>
concept LocalModel =
    StepSolvableSubscaleModel<T> &&
    CheckpointableSubscaleModel<T> &&
    ObservableSubscaleModel<T> &&
    SectionDrivenSubscaleModel<T> &&
    SectionEffectiveOperatorProvider<T>;

/// Imposes `driving` on a section local model, as DrivenSubscaleModel does for generic models.
///
/// \tparam T  model of SectionDrivenSubscaleModel
/// \param model    local model to drive
/// \param driving  end-face kinematics
template <SectionDrivenSubscaleModel T>
inline void apply_driving_state(
    T& model, const SectionDrive& driving)
{
    model.drive(driving.face_a, driving.face_b);
}

/// Section response of a local model for `request`, as RequestedEffectiveOperatorProvider does
/// for generic models.
///
/// \tparam T  model of SectionEffectiveOperatorProvider
/// \param model    local model to query
/// \param request  section width, height and finite-difference step
/// \return model.response(request.width, request.height, request.h)
template <SectionEffectiveOperatorProvider T>
[[nodiscard]] inline SectionResponse
effective_operator(
    T& model, const SectionRequest& request)
{
    return model.response(
        request.width, request.height, request.h);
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
concept MacroAware = requires(L& model, const SectionState& state) {
    model.set_macro_state(state);
};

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
concept FdTangentSettable = requires(L& model, Options options) {
    model.set_fd_tangent(options);
};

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
concept VolumeWriting = requires(L& model, const std::filesystem::path& path) {
    model.write_cell_volumes(path);
};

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
/// fe2::LocalVariant forwards it, and the committed crack_summary() otherwise. ContinuumLocal
/// models it.
///
/// \tparam L  local model type, const-qualified for a const model
template <typename L>
concept TrialCrackReporting = requires(L& model) { model.trial_cracks(); };

/// Local model whose VTK series is written under a root directory set through
/// set_vtk_root(root).
///
/// fe2::LocalVariant forwards it. XfemLocal models it.
///
/// \tparam L  local model type
template <typename L>
concept VtkRootSettable = requires(L& model, const std::filesystem::path& root) {
    model.set_vtk_root(root);
};

/// Local model whose crack files are chosen through set_crack_filter(mode), an
/// io::vtk::CrackFilter.
///
/// fe2::LocalVariant forwards it. ContinuumLocal and XfemLocal model it.
///
/// \tparam L  local model type
template <typename L>
concept CrackFilterSettable = requires(L& model, io::vtk::CrackFilter mode) {
    model.set_crack_filter(mode);
};

/// Local model whose integration-point arrays in VTK are chosen through
/// set_point_fields(profile), an io::vtk::FieldSet.
///
/// fe2::LocalVariant forwards it. ContinuumLocal and XfemLocal model it.
///
/// \tparam L  local model type
template <typename L>
concept PointFieldSettable = requires(L& model, io::vtk::FieldSet profile) {
    model.set_point_fields(profile);
};

/// Local model whose VTK geometry is written in the configuration chosen through
/// set_placement(frame), an io::vtk::Placement.
///
/// fe2::LocalVariant forwards it. ContinuumLocal and XfemLocal model it.
///
/// \tparam L  local model type
template <typename L>
concept PlacementSettable = requires(L& model, io::vtk::Placement frame) {
    model.set_placement(frame);
};

/// Local model whose volume fields in VTK are turned on or off through
/// set_vtk_emit_volume_fields(value), value a bool.
///
/// fe2::LocalVariant forwards it. ContinuumLocal and XfemLocal model it.
///
/// \tparam L  local model type
template <typename L>
concept VolumeFieldSettable = requires(L& model, bool value) {
    model.set_vtk_emit_volume_fields(value);
};

}  // namespace fall_n::fe2
