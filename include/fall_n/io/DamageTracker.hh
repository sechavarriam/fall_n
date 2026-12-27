// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::DamageTracker, an observer that evaluates a solve::FailureCriterion on every element
/// during a run and ranks the elements by their demand ratio.

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/Observer.hh>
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
/// set_observer, not in an ObserverList. It passes StepEvent::displacement, a global vector,
/// as u_local of the criterion.
///
/// \tparam ModelType  model type whose elements() bind to const elem::StructuralElement&
template <typename ModelType>
class DamageTracker {
public:
    /// Tracker of a clone of criterion, evaluated every interval steps.
    ///
    /// \param criterion  the criterion; the tracker keeps its own clone
    /// \param interval   steps between evaluations [-]; steps whose number is a multiple of it,
    ///                   step 0 included, are evaluated. Must be > 0 (not checked)
    /// \param top_n      number of elements logged by on_end and returned by top_elements [-]
    explicit DamageTracker(const solve::FailureCriterion& criterion,
                           int interval = 1,
                           std::size_t top_n = 10)
        : criterion_(criterion.clone()), interval_{interval}, top_n_{top_n}
    {
    }

    /// Logs the criterion, the interval and top_n at util::Level::info, and clears the ranking.
    void on_start(const ModelType& /*model*/)
    {
        util::info("io::DamageTracker", "Observer: DamageTracker ({}, every {} steps, top-{})",
                   criterion_->name(), interval_, top_n_);
        ranking_.clear();
    }

    /// At steps whose number is a multiple of interval, ranks the elements.
    void on_step(const solve::StepEvent& ev, const ModelType& model)
    {
        if (ev.step % interval_ != 0)
            return;

        ranking_.clear();
        const auto& elements = model.elements();
        for (std::size_t i = 0; i < elements.size(); ++i) {
            auto info = criterion_->evaluate(elements[i], i, ev.displacement);
            if (info.ratio > 0.0)
                ranking_.push_back(info);
        }

        // By decreasing ratio
        std::sort(ranking_.begin(), ranking_.end(), std::greater<>{});
    }

    /// Logs the top_n elements of the last ranking with their ratio, station, fiber and trigger
    /// label at util::Level::info.
    void on_end(const ModelType& /*model*/)
    {
        if (!util::enabled(util::Level::info)) {
            return;
        }
        util::info("io::DamageTracker", "DamageTracker: Final ranking ({})", criterion_->name());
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

    /// Indices in model.elements() of the first top_n elements of the ranking.
    [[nodiscard]] std::vector<std::size_t> top_elements() const
    {
        std::vector<std::size_t> indices;
        const std::size_t n = std::min(top_n_, ranking_.size());
        indices.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            indices.push_back(ranking_[i].element);
        return indices;
    }

    /// The criterion of the tracker, for example to call evaluate_fibers on a ranked element.
    [[nodiscard]] const solve::FailureCriterion& criterion() const noexcept { return *criterion_; }

private:
    std::unique_ptr<solve::FailureCriterion> criterion_; ///< owned clone of the criterion
    int interval_;                                       ///< steps between evaluations [-]
    /// Length of the logged and returned top list [-].
    std::size_t top_n_;
    std::vector<solve::ElementDemand> ranking_; ///< ranking of the last evaluated step
};

} // namespace fall_n::io
