#pragma once

/// \file
/// Compile-time protocol of the local models of the FE² coupling: generic concepts for a
/// subscale model that is solved step by step, checkpointed, observed, driven by some state and
/// asked for some effective operator; their section specialization LocalModel (end-face
/// kinematics in, a SectionResponse out) with the adapters apply_driving_state and
/// effective_operator [FeyelChaboche2000_FE2].

#include <concepts>
#include <cstddef>
#include <type_traits>

#include "src/analysis/LocalModelTaxonomy.hh"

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
/// - set_auto_commit(enabled): with true, solve_step commits its own trial state; the two-way
///   iteration turns it off so that every iterate can be discarded.
/// - checkpoint(): value copy of the whole state, of the nested type checkpoint_type.
/// - restore(checkpoint): puts such a copy back.
template <typename T>
concept CheckpointableSubscaleModel = requires(
    T& t,
    bool auto_commit,
    double pseudo_time,
    const typename std::remove_cvref_t<T>::checkpoint_type& checkpoint)
{
    { t.commit() };
    { t.revert() };
    { t.commit_trial_state() };
    { t.finish_step(pseudo_time) };
    { t.set_auto_commit(auto_commit) };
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

/// A subscale model that describes itself with a LocalModelTaxonomy, through a const member or a
/// static member function local_model_taxonomy().
template <typename T>
concept TaxonomyAwareSubscaleModel =
    requires(const std::remove_cvref_t<T>& t)
{
    { t.local_model_taxonomy() } -> std::same_as<LocalModelTaxonomy>;
} || requires
{
    { std::remove_cvref_t<T>::local_model_taxonomy() }
        -> std::same_as<LocalModelTaxonomy>;
};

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
    if constexpr (requires(const std::remove_cvref_t<T>& t)
                  {
                      { t.local_model_taxonomy() }
                          -> std::same_as<LocalModelTaxonomy>;
                  }) {
        return model.local_model_taxonomy();
    } else if constexpr (requires
                         {
                             { std::remove_cvref_t<T>::local_model_taxonomy() }
                                 -> std::same_as<LocalModelTaxonomy>;
                         }) {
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
    requires requires
    {
        { std::remove_cvref_t<T>::local_model_taxonomy() }
            -> std::same_as<LocalModelTaxonomy>;
    }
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

#include <memory>

#include <Eigen/Dense>

#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SectionKinematics.hh>   // SectionKinematics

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

}  // namespace fall_n::fe2
