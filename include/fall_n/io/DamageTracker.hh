// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::DamageTracker, an observer that evaluates a criterion of the elements of a model (a
/// solve::ElementCriterion, such as solve::PointDemand) on every element during a run and ranks
/// the elements by their demand ratio.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <petscvec.h>

#include <fall_n/Element.hh>
#include <fall_n/petsc/Scope.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/demand_ranks.hh>
#include <fall_n/util/log.hh>

namespace fall_n::io {

/// Observer that evaluates a criterion on every element during a run and ranks the elements.
///
/// Every interval steps it evaluates the criterion on all elements and keeps the elements with
/// a positive ratio, by decreasing ratio (ranking). It keeps no envelope of its own: the largest
/// demand over the run is part of the state of the points when their materials carry
/// mat::Envelope, and then solve::PointDemand gives it at every step and a restored checkpoint
/// brings it back. It logs a header on on_start and the top_n elements of the last ranking on
/// on_end, at util::Level::info.
///
/// It is not derived from Observer, so it goes in an Observers composite or directly to
/// set_observer, not in an ObserverList. It gives the criterion Model::displacement(), the DOF
/// field with the prescribed values in it, which the analysis brings up to date before it calls
/// the observer. The vector of unknowns of the step, StepEvent::displacement, has another layout
/// as soon as a degree of freedom is fixed.
///
/// The criterion is any solve::ElementCriterion of the element type of the model: with
/// solve::PointDemand the tracker serves a model of fiber beams, of continuum elements, of bars
/// or of shells alike.
///
/// On a model with several ranks every rank holds the ranking of the whole model, whose elements
/// are named by Model::global_element_index. The ranks exchange the demand of each element at each
/// evaluated step; with the scope petsc::Scope::this_rank a rank ranks its own and nothing is
/// exchanged.
///
/// \tparam ModelType  model type; the criterion evaluates its elements, read only
template <typename ModelType>
class DamageTracker {
public:
    /// What the criterion evaluates: the element type of the model, or the read-only
    /// elem::ElementRef of a model of several types.
    using element_type = solve::detail::ReadElement<ModelType>;

    /// Tracker of a clone of a criterion of the FailureCriterion interface, evaluated every
    /// interval steps on the elements of a model of the handle Element<3>.
    ///
    /// \param criterion  the criterion; the tracker keeps its own clone
    /// \param interval   steps between evaluations [-]; steps whose number is a multiple of it,
    ///                   step 0 included, are evaluated. Must be > 0 (not checked)
    /// \param top_n      number of elements logged by on_end and returned by top_elements [-]
    /// \param scope      the elements of every rank of the model, or those of this rank
    explicit DamageTracker(const solve::FailureCriterion& criterion,
                           int interval = 1,
                           std::size_t top_n = 10,
                           petsc::Scope scope = petsc::Scope::all_ranks)
        requires std::same_as<element_type, Element<3>>
        : evaluate_{[kept = std::shared_ptr<const solve::FailureCriterion>{criterion.clone()}](
                        const element_type& element, std::size_t index, petsc::DofField u) {
              return kept->evaluate(element, index, u);
          }},
          name_{criterion.name()},
          interval_{interval},
          top_n_{top_n},
          scope_{scope}
    {
    }

    /// Tracker of a copy of a criterion of the element type of the model, evaluated every
    /// interval steps on the elements by their own type.
    ///
    /// \tparam C         criterion type, a criterion of element_type that is not taken through
    ///                   the FailureCriterion interface
    /// \param criterion  the criterion; the tracker keeps a copy
    /// \param interval   steps between evaluations [-]; steps whose number is a multiple of it,
    ///                   step 0 included, are evaluated. Must be > 0 (not checked)
    /// \param top_n      number of elements logged by on_end and returned by top_elements [-]
    /// \param scope      the elements of every rank of the model, or those of this rank
    template <class C>
        requires solve::ElementCriterion<C, element_type> &&
                     (!solve::detail::InterfaceCriterion<C, element_type>) &&
                     std::copy_constructible<C>
    explicit DamageTracker(const C& criterion,
                           int interval = 1,
                           std::size_t top_n = 10,
                           petsc::Scope scope = petsc::Scope::all_ranks)
        : evaluate_{[criterion](const element_type& element, std::size_t index, petsc::DofField u) {
              return criterion.evaluate(element, index, u);
          }},
          name_{criterion.name()},
          interval_{interval},
          top_n_{top_n},
          scope_{scope}
    {
    }

    /// Logs the criterion, the interval and top_n at util::Level::info, and clears the ranking.
    void on_start(const ModelType& /*model*/)
    {
        util::info("io::DamageTracker", "Observer: DamageTracker ({}, every {} steps, top-{})",
                   name_, interval_, top_n_);
        ranking_.clear();
    }

    /// At steps whose number is a multiple of interval, ranks the elements by the demand that
    /// the criterion gives at the displacement of the model.
    void on_step(const solve::StepEvent& ev, const ModelType& model)
    {
        if (ev.step % interval_ != 0)
            return;

        ranking_.clear();
        const auto& elements = model.elements();
        const auto rank_elements = [&] {
            for (std::size_t i = 0; i < elements.size(); ++i) {
                auto info = evaluate_(elements[i], i, model.displacement());
                if (info.ratio > 0.0) {
                    ranking_.push_back(std::move(info));
                }
            }
        };
        if (scope_ == petsc::Scope::all_ranks) {
            petsc::detail::run_on_ranks(solve::detail::comm_of(model), rank_elements);
        } else {
            rank_elements();
        }

        std::ranges::sort(ranking_, solve::detail::DemandOrder{});
        if (scope_ == petsc::Scope::all_ranks) {
            ranking_ = solve::detail::share_demands(model, std::move(ranking_));
        }
    }

    /// Logs the top_n elements of the last ranking with their ratio, station, fiber and trigger
    /// label at util::Level::info.
    void on_end(const ModelType& /*model*/)
    {
        if (!util::enabled(util::Level::info)) {
            return;
        }
        util::info("io::DamageTracker", "DamageTracker: Final ranking ({})", name_);
        const std::size_t n = std::min(top_n_, ranking_.size());
        for (std::size_t i = 0; i < n; ++i) {
            const auto& info = ranking_[i];
            util::info("io::DamageTracker",
                       "#{}: element {} \u2014 damage_index = {:.6f} (GP {}, fiber {}, {})", i + 1,
                       info.element, info.ratio, info.point_id, info.fiber, info.trigger);
        }
    }

    /// Elements with a positive ratio at the last evaluated step, by decreasing ratio.
    [[nodiscard]] std::span<const solve::ElementDemand> ranking() const noexcept
    {
        return ranking_;
    }

    /// Indices in model.elements() of the first top_n elements of the ranking; their places in the
    /// whole model when the ranking is that of several ranks.
    [[nodiscard]] std::vector<std::size_t> top_elements() const
    {
        std::vector<std::size_t> indices;
        const std::size_t n = std::min(top_n_, ranking_.size());
        indices.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            indices.push_back(ranking_[i].element);
        return indices;
    }

private:
    /// The demand of one element: (element, index in model.elements(), displacement vector).
    using EvalFn =
        std::function<solve::ElementDemand(const element_type&, std::size_t, petsc::DofField)>;
    EvalFn evaluate_;  ///< the criterion, kept as the demand of one element
    std::string name_; ///< name of the criterion, for the log
    int interval_;     ///< steps between evaluations [-]
    /// Length of the logged and returned top list [-].
    std::size_t top_n_;
    petsc::Scope scope_;                        ///< whose elements the ranking holds
    std::vector<solve::ElementDemand> ranking_; ///< ranking of the last evaluated step
};

} // namespace fall_n::io
