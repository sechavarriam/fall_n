// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Observer protocol of the analyses: StepEvent, the state handed to observers after each
/// converged step; Observer, the virtual base; ObserverList, a run-time list that owns its
/// observers; Observers, a composite fixed at compile time; and detail::Callbacks, the
/// type-erased triple of on_start, on_step and on_end that an analysis stores. Observer and
/// Composite patterns of [Gamma1995_GoFDesignPatterns].

#include <fall_n/petsc/vec.hh>

#include <cstddef>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <concepts>

#include <petsc.h>

namespace fall_n::solve {

/// State of one converged step, handed by value to every observer and step director.
///
/// The two vectors are borrowed PETSc handles of the engine, valid only during the call that
/// receives the event; an observer that keeps them past the call copies them (VecDuplicate and
/// VecCopy). The engine builds the event after it has written the converged step into the
/// model, and after the commit of the material state when its commit rule is on.
struct StepEvent {
    PetscInt step; ///< number of the step as the engine counts it [-]
    /// Position after the step: physical time [T] for DynamicAnalysis, load parameter [-] for
    /// NonlinearAnalysis, length travelled along the path for ArcLength.
    double time;
    /// Global displacement vector u of the engine, displacements [L] and rotations [rad];
    /// prescribed values are not in it. Borrowed, valid only during the call.
    petsc::Unknowns displacement;
    /// Global velocity vector u̇ [L/T], [rad/T] of DynamicAnalysis; null for a static engine.
    /// Borrowed, valid only during the call.
    petsc::Unknowns velocity;
};

/// Virtual base of an observer held by an ObserverList.
///
/// An analysis calls on_step after every converged step. The batch entry points
/// (DynamicAnalysis::solve, NonlinearAnalysis::solve_incremental) also call on_start once
/// before the first step and on_end once when the run ends; the single-step API (step,
/// step_until, step_n) calls only on_step. The observer reads the model through its const
/// accessors and changes nothing in it.
///
/// \tparam ModelType  model type of the analysis, such as fall_n::Model
template <typename ModelType>
class Observer {
public:
    /// Virtual, so that a list deletes each observer through the base.
    virtual ~Observer() = default;

    /// Called once before the first step; does nothing by default.
    ///
    /// \param model  the model of the analysis, read only
    virtual void on_start([[maybe_unused]] const ModelType& model) {}

    /// Called after every converged step, once the model holds the converged state.
    ///
    /// \param event  step number, time and borrowed vectors of the step
    /// \param model  the model of the analysis, read only, at the converged state
    virtual void on_step(const StepEvent& event, const ModelType& model) = 0;

    /// Called once when a batch run ends, also when it ends on a failed step and the engine
    /// returns normally; not called when the run throws. Does nothing by default.
    ///
    /// \param model  the model of the analysis, read only
    virtual void on_end([[maybe_unused]] const ModelType& model) {}
};

/// Run-time list of observers, each owned through std::unique_ptr<Observer<ModelType>>.
///
/// For observers chosen while the program runs, such as from an input file. Each call goes
/// through one virtual dispatch per observer, in insertion order.
///
/// \tparam ModelType  model type of the analysis
template <typename ModelType>
class ObserverList {
    /// Owned observers, in insertion order.
    std::vector<std::unique_ptr<Observer<ModelType>>> children_;

public:
    /// Constructs an observer of type Derived in the list and returns it for further setup.
    ///
    /// \tparam Derived  observer type, derived from Observer<ModelType> (checked by the constraint)
    /// \param args   arguments forwarded to the constructor of Derived
    /// \return the constructed observer; the list owns it, and the reference stays valid while the
    ///         list lives
    template <typename Derived, typename... Args>
        requires std::derived_from<Derived, Observer<ModelType>>
    Derived& add(Args&&... args)
    {
        auto p = std::make_unique<Derived>(std::forward<Args>(args)...);
        auto& ref = *p;
        children_.push_back(std::move(p));
        return ref;
    }

    /// Takes ownership of an observer built by the caller.
    ///
    /// \tparam Derived  observer type, derived from Observer<ModelType> (checked by the constraint)
    /// \param p      the observer; the list takes ownership
    /// \return the observer, owned by the list
    /// \pre p is not null (not checked)
    template <typename Derived>
        requires std::derived_from<Derived, Observer<ModelType>>
    Derived& add(std::unique_ptr<Derived> p)
    {
        auto& ref = *p;
        children_.push_back(std::move(p));
        return ref;
    }

    /// Calls on_start of every observer, in insertion order.
    void on_start(const ModelType& m)
    {
        for (auto& c : children_)
            c->on_start(m);
    }

    /// Calls on_step of every observer, in insertion order.
    void on_step(const StepEvent& ev, const ModelType& m)
    {
        for (auto& c : children_)
            c->on_step(ev, m);
    }

    /// Calls on_end of every observer, in insertion order.
    void on_end(const ModelType& m)
    {
        for (auto& c : children_)
            c->on_end(m);
    }

    /// Number of observers in the list.
    [[nodiscard]] std::size_t num_observers() const noexcept { return children_.size(); }
    /// True when the list holds no observer.
    [[nodiscard]] bool is_empty() const noexcept { return children_.empty(); }
};

/// Composite observer fixed at compile time: the parts are values in a std::tuple.
///
/// Each call is expanded by a fold expression into one direct call per part, in the order of
/// the parts, with no heap allocation and no virtual dispatch. The parts need not derive from
/// Observer; each needs on_start, on_step and on_end with the signatures of Observer.
///
/// \code
/// auto obs = fall_n::solve::make_composite_observer<ModelType>(progress, recorder);
/// analysis.set_observer(obs);  // obs must outlive the analysis run
/// \endcode
///
/// \tparam ModelType  model type of the analysis
/// \tparam Parts   observer types, each with on_start(const ModelType&),
///                 on_step(const StepEvent&, const ModelType&) and on_end(const ModelType&)
template <typename ModelType, typename... Parts>
class Observers {
    std::tuple<Parts...> observers_; ///< the parts, owned by value

public:
    /// Takes the parts by value.
    explicit Observers(Parts... obs) : observers_(std::move(obs)...) {}

    /// Calls on_start of every part, in order.
    void on_start(const ModelType& m)
    {
        std::apply([&m](auto&... obs) { (obs.on_start(m), ...); }, observers_);
    }

    /// Calls on_step of every part, in order.
    void on_step(const StepEvent& ev, const ModelType& m)
    {
        std::apply([&ev, &m](auto&... obs) { (obs.on_step(ev, m), ...); }, observers_);
    }

    /// Calls on_end of every part, in order.
    void on_end(const ModelType& m)
    {
        std::apply([&m](auto&... obs) { (obs.on_end(m), ...); }, observers_);
    }

    /// Part number N, counted from 0 in the order of Parts.
    template <std::size_t N>
    auto& get() noexcept
    {
        return std::get<N>(observers_);
    }

    /// Part number N, read only.
    template <std::size_t N>
    const auto& get() const noexcept
    {
        return std::get<N>(observers_);
    }

    /// The part of type T; T must occur once in Parts (checked at compile time).
    template <typename T>
    T& get() noexcept
    {
        return std::get<T>(observers_);
    }

    /// The part of type T, read only.
    template <typename T>
    const T& get() const noexcept
    {
        return std::get<T>(observers_);
    }
};

/// Builds an Observers from its parts, deducing Parts from the arguments.
///
/// \tparam ModelType  model type of the analysis, given explicitly
/// \tparam Parts   deduced; the stored types are std::remove_cvref_t<Parts>
/// \param obs      the parts, copied or moved into the composite
/// \return the composite observer
template <typename ModelType, typename... Parts>
auto make_composite_observer(Parts&&... obs)
{
    return Observers<ModelType, std::remove_cvref_t<Parts>...>(std::forward<Parts>(obs)...);
}

} // namespace fall_n::solve

namespace fall_n::solve::detail {

/// Type-erased observer that an analysis stores: one std::function per protocol call.
///
/// An empty member is skipped by the analysis. make_callbacks fills the three members from any
/// object with the protocol.
///
/// \tparam ModelType  model type of the analysis
template <typename ModelType>
struct Callbacks {
    /// Called before the first step.
    std::function<void(const ModelType&)> on_start;
    /// Called after each converged step.
    std::function<void(const StepEvent&, const ModelType&)> on_step;
    std::function<void(const ModelType&)> on_end; ///< called after the last step
};

/// Wraps an object with on_start, on_step and on_end into Callbacks that call it.
///
/// \tparam ModelType  model type of the analysis, given explicitly
/// \tparam Obs     any type with the three members of the protocol, such as an Observers, an
///                 ObserverList or an Observer subclass
/// \param obs      the observer; the callbacks keep a reference to it
/// \return the three callbacks
/// \pre obs outlives every use of the returned callbacks (not checked)
template <typename ModelType, typename Obs>
Callbacks<ModelType> make_callbacks(Obs& obs)
{
    return Callbacks<ModelType>{
        .on_start = [&obs](const ModelType& m) { obs.on_start(m); },
        .on_step = [&obs](const StepEvent& ev, const ModelType& m) { obs.on_step(ev, m); },
        .on_end = [&obs](const ModelType& m) { obs.on_end(m); },
    };
}

} // namespace fall_n::solve::detail
