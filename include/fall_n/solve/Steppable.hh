// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Concepts of the analysis engines that advance one step at a time: solve::Steppable,
/// solve::Checkpointable and solve::TrialControllable, and the step-size interface
/// solve::StepSizeReadable, solve::StepSizeSettable and solve::StepSizeControllable. Also
/// solve::Handoff, the borrowed state that one engine passes to the next. NonlinearAnalysis,
/// whose time axis is the control parameter p, and DynamicAnalysis, whose time axis is the
/// physical time t, model these concepts.

#include <concepts>
#include <petsc.h>
#include <type_traits>

#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/StepDirector.hh>

namespace fall_n::solve {

/// Analysis engine that advances its solution one step at a time along a time axis.
///
/// The time axis is the control parameter p ∈ [0, 1] of NonlinearAnalysis [-] or the
/// physical time t of DynamicAnalysis [T]. step, step_until and step_n only move forward along
/// it. Between two calls the caller can read the model, change parameters of the engine, or
/// hand its state to another engine (Handoff).
///
/// Requirements, checked at compile time:
/// - `step()` advances one step and returns a value convertible to bool, true when the step
///   converged;
/// - `step_until(target)` advances until the time reaches target, or until the StepDirector of
///   the engine returns a verdict other than StepVerdict::proceed, and returns the verdict;
/// - `step_n(n)` advances n steps under the same director and returns the verdict;
/// - `time()`, on a const engine, returns the position on the time axis;
/// - `num_steps()`, on a const engine, returns the number of steps taken.
///
/// \tparam S  engine type
template <typename S>
concept Steppable = requires(S& solver, const S& csolver, double target, int n) {
    { solver.step() } -> std::convertible_to<bool>;
    { solver.step_until(target) } -> std::same_as<StepVerdict>;
    { solver.step_n(n) } -> std::same_as<StepVerdict>;
    { csolver.time() } -> std::convertible_to<double>;
    { csolver.num_steps() } -> std::convertible_to<PetscInt>;
};

/// Steppable engine whose state can be copied and put back, so that a caller can undo a step.
///
/// Requirements, checked at compile time:
/// - `Steppable<S>`;
/// - a nested type `checkpoint_type`, the copy of the state of the engine and its model;
/// - `checkpoint()`, on a const engine, returns a `checkpoint_type`;
/// - `restore(checkpoint)` takes a `const checkpoint_type&`, puts that state back and
///   returns void.
///
/// solve::adapt_steps requires it to undo a step, failed or too long, and retry it shorter.
///
/// \tparam S  engine type; cv-qualifiers and references are removed before the nested type
///            is looked up
template <typename S>
concept Checkpointable =
    Steppable<S> && requires(S& solver,
                             const S& csolver,
                             const typename std::remove_cvref_t<S>::checkpoint_type& checkpoint) {
        typename std::remove_cvref_t<S>::checkpoint_type;
        { csolver.checkpoint() } -> std::same_as<typename std::remove_cvref_t<S>::checkpoint_type>;
        { solver.restore(checkpoint) } -> std::same_as<void>;
    };

/// Who commits an accepted step of an analysis engine in its model.
enum class CommitRule {
    /// The engine commits every accepted step in the model: its displacement and the history
    /// of the elements are accepted together. The default.
    automatic,
    /// An accepted step stays as the trial state of the model, its trial displacement and the
    /// trial history of the elements; the caller commits it.
    manual
};

/// Whether the post-step pipeline of an engine calls the observer's on_step and its monitor.
enum class Notification {
    /// The pipeline notifies after every accepted step. The default.
    on,
    /// The pipeline sends no step notification.
    off
};

/// Whether an analysis engine writes its step trace through util::log.
enum class Trace {
    /// The engine writes the trace. The default.
    on,
    /// The engine writes no trace.
    off
};

/// Engine whose accepted steps can be left as trial states, to be committed by the caller.
///
/// Requirements, checked at compile time:
/// - `set_commit_rule(rule)` takes a CommitRule and returns void. With CommitRule::automatic,
///   every accepted step commits the material state of the model. With CommitRule::manual, an
///   accepted step only copies its solution into the model and leaves the material state as a
///   trial state;
/// - `commit()` returns void and commits the current trial state.
///
/// The concept does not require Steppable.
///
/// \tparam S  engine type
template <typename S>
concept TrialControllable = requires(S& solver, CommitRule rule) {
    { solver.set_commit_rule(rule) } -> std::same_as<void>;
    { solver.commit() } -> std::same_as<void>;
};

/// Engine that reports the size of its next step through time_step(), convertible to double:
/// the increment Δp of the control parameter [-] for NonlinearAnalysis, the time step Δt [T] for
/// DynamicAnalysis.
///
/// fe2::Analysis reads the increment of the macro step through it.
///
/// \tparam S  engine type, used through a non-const reference
template <typename S>
concept StepSizeReadable = requires(S& solver) {
    { solver.time_step() } -> std::convertible_to<double>;
};

/// Engine whose next step size is set through set_time_step(h), h a double: Δp [-] or Δt [T],
/// as for StepSizeReadable.
///
/// solve::adapt_steps and fe2::Analysis size the next step through it.
///
/// \tparam S  engine type, used through a non-const reference
template <typename S>
concept StepSizeSettable = requires(S& solver, double h) { solver.set_time_step(h); };

/// Engine whose step size is read and set, StepSizeReadable and StepSizeSettable.
///
/// fe2::Analysis shortens and restores the macro step through it. NonlinearAnalysis and
/// DynamicAnalysis model it.
///
/// \tparam S  engine type, used through a non-const reference
template <typename S>
concept StepSizeControllable = StepSizeReadable<S> && StepSizeSettable<S>;

/// State that one analysis engine hands to the next, such as a preload to a dynamic run.
///
/// The vectors are borrowed. They belong to the engine that made the Handoff and stay valid
/// while that engine lives; its next step overwrites them. A caller that keeps the state
/// longer copies the vectors (VecDuplicate, then VecCopy). Both vectors are global vectors
/// of the DM of the model, so they hold the free degrees of freedom only.
struct Handoff {
    petsc::Unknowns displacement{}; ///< displacement u [L] (rotations in [rad]); borrowed
    petsc::Unknowns velocity{};     ///< velocity [L/T]; borrowed; null for a static engine
    double time{0.0};               ///< control parameter p [-] or physical time t [T]
    PetscInt step{0};               ///< number of steps the engine had taken
};

} // namespace fall_n::solve
