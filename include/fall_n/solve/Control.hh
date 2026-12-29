// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Incremental control laws of a nonlinear analysis: the solve::Control concept, LoadControl,
/// DisplacementControl, and CustomControl with make_control. A law maps the pseudo-time p to the
/// load factors and the prescribed displacements of the model.

#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/solve/capabilities.hh>

namespace fall_n::solve {

/// An incremental control law: scheme.apply(p, model) sets the load factor and the prescribed
/// displacements of the model for the pseudo-time p.
///
/// The concept checks only that the call compiles. Its semantic requirement, not checked, is
/// that apply is absolute: the state it sets depends on p alone, never on earlier calls, so a
/// step can be retried from a checkpoint by calling apply again with any p.
///
/// The arguments are p, the pseudo-time [-], 0 at the start and 1 at the full reference load
/// or target displacement, and model, the Model whose trial load factor
/// (Model::set_load_factor) and prescribed values the law sets (borrowed). The residual of
/// the model is r = f_int − λ f_ref with that load factor.
///
/// \tparam S      control law type
/// \tparam ModelType model type passed by pointer to apply
template <typename S, typename ModelType>
concept Control = requires(S& scheme, double p, ModelType* model) { scheme.apply(p, model); };

/// Load control; the default law of NonlinearAnalysis.
///
/// Without a combination every load case of the model goes to the load factor p, which is the
/// proportional loading of the whole load. With one, each case of the combination goes to p
/// times its coefficient, and the cases that it does not name keep the load factor that the
/// model holds: a case that an earlier run loaded stays sustained.
///
/// \code
/// solve::LoadControl{};                                   // every case to p
/// solve::LoadControl{{{"dead", 1.2}, {"live", 1.6}}};     // 1.2 D + 1.6 L, scaled by p
/// \endcode
struct LoadControl {
    /// Cases that the law moves, each to p times its coefficient; empty moves every case to p.
    bc::LoadCombination combination{};

    /// Sets the load factors of the model for the pseudo-time p.
    ///
    /// \param p      pseudo-time [-]
    /// \param model  model whose trial load factors are set (borrowed)
    /// \throws fall_n::Error of kind usage when the combination names a load case that the
    ///         model does not have
    template <typename ModelType>
    void apply(double p, ModelType* model) const
    {
        if (combination.empty()) {
            detail::load_every_case(*model, p);
        } else {
            detail::load_combination(*model, combination, p);
        }
    }
};

/// Displacement control of one or more degrees of freedom, with an optional load combination.
///
/// At pseudo-time p the law sets
///
///     prescribed value of target i = p · value_i.
///
/// Without a combination it does not touch the load factors of the model, so the load that an
/// earlier run left accepted stays sustained. With one, each case of the combination goes to
/// p times its coefficient, as in LoadControl.
///
/// The law changes values only, not the section of the DMPlex, so each controlled degree of
/// freedom must have been constrained (Model::fix or Model::prescribe) before Model::setup().
///
/// \code
/// // One degree of freedom: pushover of node 42, DOF 0, to 0.01
/// DisplacementControl dc{{.node = 42, .dof = 0, .value = 0.01}};
///
/// // Two degrees of freedom while the load case "live" grows to half its loads
/// DisplacementControl dc2{{{.node = 10, .dof = 0, .value = 0.01},
///                          {.node = 11, .dof = 0, .value = 0.01}},
///                         bc::LoadCombination{{"live", 0.5}}};
/// \endcode
struct DisplacementControl {
    /// One controlled degree of freedom and the value it reaches at p = 1.
    ///
    /// The fields follow the order of use: the node, its degree of freedom and the value.
    struct Target {
        /// User id of the node, the key of Domain::node(id); 0 by default.
        std::size_t node{0};
        /// Index of the degree of freedom within the node; 0 by default.
        std::size_t dof{0};
        /// Value at p = 1, [L] for a translation, [rad] for a rotation; 0 by default.
        double value{0.0};
    };

    std::vector<Target> targets; ///< controlled degrees of freedom
    /// Load cases that the law moves, each to p times its coefficient; empty leaves the load
    /// factors of the model as they are.
    bc::LoadCombination combination{};

    /// Controls one degree of freedom.
    ///
    /// \param target       degree of freedom and its value at p = 1
    /// \param combination  load cases that grow with p; empty, the default, holds the load
    DisplacementControl(Target target, bc::LoadCombination combination = {})
        : targets{target}, combination{std::move(combination)}
    {
    }

    /// Controls several degrees of freedom.
    ///
    /// \param dofs         controlled degrees of freedom with their values at p = 1
    /// \param combination  load cases that grow with p; empty, the default, holds the load
    DisplacementControl(std::vector<Target> dofs, bc::LoadCombination combination = {})
        : targets{std::move(dofs)}, combination{std::move(combination)}
    {
    }

    /// Sets the prescribed value p · value of every target, and the load factors of the
    /// combination when there is one.
    ///
    /// The values go through Model::queue_prescribed and one Model::flush_prescribed.
    ///
    /// \param p      pseudo-time [-]
    /// \param model  model whose prescribed values and load factors change (borrowed)
    /// \throws fall_n::Error of kind usage from Model::queue_prescribed when a target was not
    ///         constrained before Model::setup()
    template <typename ModelType>
    void apply(double p, ModelType* model)
    {
        // Without a combination the load factors stay as the model holds them.
        if (!combination.empty()) {
            detail::load_combination(*model, combination, p);
        }

        // Move each controlled degree of freedom to p times its target.
        for (const auto& [node, dof, target] : targets) {
            model->queue_prescribed(node, dof, p * target);
        }
        model->flush_prescribed();
    }
};

/// Control law given by a callable, called as function(p, model).
///
/// \code
/// auto scheme = make_control([](double p, auto* m) {
///     m->set_load_factor(std::sqrt(p));
///     m->set_prescribed(42, 0, p * 0.01);
/// });
/// \endcode
///
/// \tparam F callable with signature void(double, ModelType*); it should be absolute in p, as
///           the Control concept asks
template <typename F>
struct CustomControl {
    F function; ///< the wrapped control law

    /// Calls function(p, model).
    template <typename ModelType>
    void apply(double p, ModelType* model)
    {
        function(p, model);
    }
};

/// Deduces CustomControl<F> from the callable.
template <typename F>
CustomControl(F) -> CustomControl<F>;

/// Wraps a callable as a CustomControl, storing a decayed copy (or the moved callable).
///
/// \param f  control law callable as void(double p, ModelType* model)
/// \return CustomControl<std::decay_t<F>> holding f
template <typename F>
auto make_control(F&& f)
{
    return CustomControl<std::decay_t<F>>{std::forward<F>(f)};
}

} // namespace fall_n::solve
