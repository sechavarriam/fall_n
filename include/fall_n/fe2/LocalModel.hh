#pragma once

// =============================================================================
//  SubscaleModelConcepts -- generic compile-time contracts for local models
// =============================================================================
//
//  The original FE2 path in fall_n evolved around a section-specialized local
//  model contract: beam kinematics are imposed, a section law is recovered,
//  and that law is reinjected at the macro scale.
//
//  That path remains the production route today, but it is not yet the right
//  abstraction level for future local models that may:
//
//    - expose a different effective operator than a beam-section law,
//    - accept driving data richer than SectionKinematics,
//    - belong to a different local discretization family (XFEM, DG, DPG,
//      operator surrogates, etc.), or
//    - participate in multiscale workflows that still require rollback,
//      observation, and deterministic orchestration.
//
//  This header introduces small, orthogonal concepts that capture those
//  generic lifecycle responsibilities without imposing a specific FE2 section
//  ontology on every future subscale model.
//
//  The design goal is:
//
//    - zero runtime cost in the hot path,
//    - explicit SOLID-friendly seams at compile time,
//    - preservation of the current typed multiscale pipeline,
//    - and a migration path from "section-local model" toward "abstract local
//      subproblem" without forcing type erasure into the normative API.
//
// =============================================================================

#include <concepts>
#include <cstddef>
#include <type_traits>

#include "src/analysis/LocalModelTaxonomy.hh"

namespace fall_n::fe2 {

template <typename T>
concept StepSolvableSubscaleModel = requires(T& t, double pseudo_time)
{
    { t.solve_step(pseudo_time) };
};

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

template <typename T>
concept ObservableSubscaleModel = requires(const T& t)
{
    { t.element_id() } -> std::convertible_to<std::size_t>;
};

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

template <typename T, typename DrivingStateT>
concept DrivenSubscaleModel = requires(T& t, const DrivingStateT& driving_state)
{
    { t.apply_driving_state(driving_state) };
};

template <typename T, typename EffectiveOperatorT>
concept EffectiveOperatorProvider = requires(T& t)
{
    { t.effective_operator() } -> std::convertible_to<EffectiveOperatorT>;
};

template <typename T, typename RequestT, typename EffectiveOperatorT>
concept RequestedEffectiveOperatorProvider = requires(
    T& t, const RequestT& request)
{
    { t.effective_operator(request) } -> std::convertible_to<EffectiveOperatorT>;
};

template <typename T,
          typename DrivingStateT,
          typename EffectiveOperatorT>
concept SubscaleModel =
    StepSolvableSubscaleModel<T> &&
    CheckpointableSubscaleModel<T> &&
    ObservableSubscaleModel<T> &&
    DrivenSubscaleModel<T, DrivingStateT> &&
    EffectiveOperatorProvider<T, EffectiveOperatorT>;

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

// =============================================================================
//  LocalModelAdapter — concept and type-erased handle for FE² sub-models
// =============================================================================
//
//  Defines the interface that any persistent sub-model solver must satisfy
//  in order to participate in a MultiscaleAnalysis coupling loop.
//
//  Concrete models (NonlinearSubModelEvolver, future LinearSubModel, etc.)
//  satisfy the concept directly.  The typed path is the normative public
//  surface used by the publication-ready multiscale API.
//
//  When heterogeneous storage is needed (std::vector<LocalModelHandle>),
//  the type-erased handle below is available as an experimental utility.
//  It is intentionally kept out of the normative public API until exact
//  checkpoint/restore semantics are completed for the erased path.
//
//  Pattern follows FEM_Element (Concept/Model/Handle) — see FEM_Element.hh.
//
// =============================================================================

#include <memory>

#include <Eigen/Dense>

#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SectionKinematics.hh>   // SectionKinematics

namespace fall_n::fe2 {

// =============================================================================
//  FE2-specialized section contract
// =============================================================================
//
//  The generic subscale-model concepts now live one level higher in
//  analysis/SubscaleModelConcepts.hh.  The current FE2 production path is a
//  stricter specialization of that generic family:
//
//    - the driving data are beam-section kinematics on two end faces;
//    - the effective operator is a homogenized section law;
//    - and the local solve remains fully checkpointable and observable.
//
//  This preserves the current typed FE2 hot path while making it explicit that
//  "section-local model" is only one realization of the broader subscale-model
//  architecture.

struct SectionDrive {
    SectionKinematics face_a{};
    SectionKinematics face_b{};
};

struct SectionRequest {
    double width{0.0};
    double height{0.0};
    double h{1.0e-6};
};

template <typename T>
concept SectionDrivenSubscaleModel = requires(
    T& t,
    const SectionDrive& driving)
{
    { t.drive(driving.face_a, driving.face_b) };
};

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

template <typename T>
concept LocalModel =
    StepSolvableSubscaleModel<T> &&
    CheckpointableSubscaleModel<T> &&
    ObservableSubscaleModel<T> &&
    SectionDrivenSubscaleModel<T> &&
    SectionEffectiveOperatorProvider<T>;

template <SectionDrivenSubscaleModel T>
inline void apply_driving_state(
    T& model, const SectionDrive& driving)
{
    model.drive(driving.face_a, driving.face_b);
}

template <SectionEffectiveOperatorProvider T>
[[nodiscard]] inline SectionResponse
effective_operator(
    T& model, const SectionRequest& request)
{
    return model.response(
        request.width, request.height, request.h);
}

// =============================================================================
//  LocalModelHandle — experimental type-erased wrapper (value semantics,
//  move-only)
// =============================================================================

class LocalModelHandle {

    // ── Inner concept (virtual interface) ─────────────────────────

    struct Concept {
        virtual ~Concept() = default;

        virtual void update_kinematics(const SectionKinematics& kin_A,
                                       const SectionKinematics& kin_B) = 0;
        virtual void solve_step(double time) = 0;

        virtual Eigen::Matrix<double,6,6>
            section_tangent(double w, double h, double pert) = 0;
        virtual Eigen::Vector<double,6>
            section_forces(double w, double h) = 0;
        virtual SectionResponse
            section_response(double w, double h, double pert) = 0;

        virtual void commit_state() = 0;
        virtual void revert_state() = 0;
        virtual void commit_trial_state() = 0;
        virtual void end_of_step(double time) = 0;
        virtual void set_auto_commit(bool enabled) = 0;
        virtual std::unique_ptr<Concept> clone_checkpointed_model() const = 0;

        virtual std::size_t parent_element_id() const = 0;
    };

    // ── Inner model (type-specific bridge) ────────────────────────

    template <LocalModel T>
    struct Model final : Concept {
        T adapter_;

        explicit Model(T a) : adapter_(std::move(a)) {}

        void update_kinematics(const SectionKinematics& kA,
                               const SectionKinematics& kB) override
        { adapter_.update_kinematics(kA, kB); }

        void solve_step(double time) override
        { adapter_.solve_step(time); }

        Eigen::Matrix<double,6,6>
        section_tangent(double w, double h, double pert) override
        { return adapter_.section_tangent(w, h, pert); }

        Eigen::Vector<double,6>
        section_forces(double w, double h) override
        { return adapter_.section_forces(w, h); }
        SectionResponse
        section_response(double w, double h, double pert) override
        { return adapter_.section_response(w, h, pert); }

        void commit_state() override { adapter_.commit_state(); }
        void revert_state() override { adapter_.revert_state(); }
        void commit_trial_state() override { adapter_.commit_trial_state(); }
        void end_of_step(double time) override { adapter_.end_of_step(time); }
        void set_auto_commit(bool enabled) override
        { adapter_.set_auto_commit(enabled); }
        std::unique_ptr<Concept> clone_checkpointed_model() const override
        { return nullptr; }

        std::size_t parent_element_id() const override
        { return adapter_.parent_element_id(); }
    };

    // ── Pimpl ─────────────────────────────────────────────────────

    std::unique_ptr<Concept> pimpl_;

public:

    // ── Construct from any LocalModelAdapter ─────────────────────

    template <LocalModel T>
        requires (!std::same_as<std::remove_cvref_t<T>, LocalModelHandle>)
    LocalModelHandle(T adapter)                                          // NOLINT
        : pimpl_(std::make_unique<Model<std::remove_cvref_t<T>>>(
              std::move(adapter))) {}

    // ── Move-only (sub-models own PETSc resources → non-copyable) ─

    LocalModelHandle(LocalModelHandle&&) noexcept = default;
    LocalModelHandle& operator=(LocalModelHandle&&) noexcept = default;
    ~LocalModelHandle() = default;

    LocalModelHandle(const LocalModelHandle&) = delete;
    LocalModelHandle& operator=(const LocalModelHandle&) = delete;

    // ── Forwarding interface ─────────────────────────────────────

    void update_kinematics(const SectionKinematics& kA,
                           const SectionKinematics& kB)
    { pimpl_->update_kinematics(kA, kB); }

    void solve_step(double time)
    { pimpl_->solve_step(time); }

    auto section_tangent(double w, double h, double pert = 1e-6)
        -> Eigen::Matrix<double,6,6>
    { return pimpl_->section_tangent(w, h, pert); }

    auto section_forces(double w, double h)
        -> Eigen::Vector<double,6>
    { return pimpl_->section_forces(w, h); }
    auto section_response(double w, double h, double pert = 1e-6)
        -> SectionResponse
    { return pimpl_->section_response(w, h, pert); }

    void commit_state()       { pimpl_->commit_state(); }
    void revert_state()       { pimpl_->revert_state(); }
    void commit_trial_state() { pimpl_->commit_trial_state(); }
    void end_of_step(double time) { pimpl_->end_of_step(time); }
    void set_auto_commit(bool enabled) { pimpl_->set_auto_commit(enabled); }

    auto parent_element_id() const -> std::size_t
    { return pimpl_->parent_element_id(); }
};

}  // namespace fall_n::fe2
