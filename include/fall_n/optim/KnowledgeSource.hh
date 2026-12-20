// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once
/// \file
/// Knowledge sources of the cultural-algorithm belief space and the `KnowledgeSource`
/// concept. Each source distils the accepted elite into a bias and injects it into the
/// traits of a candidate. The five sources (normative, situational, domain, history and
/// topographic) follow the cultural-algorithm literature [Reynolds1994_CulturalAlgorithms]
/// [ReynoldsPeng2004_KnowledgeSources] [Maheri2021_CulturalAlgorithmSurvey], which is also
/// the basis of a tuned-inerter-damper study [LaraEchavarria2024_CA_TID].

#include <fall_n/optim/Individual.hh>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <deque>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace fall_n::optim {

/// Knowledge source of a belief space, updated from the elite and applied to candidates.
///
/// A type models the concept when a mutable object `k` and a const object `ck` support
/// these calls.
/// - `k.update(elite, space)` returns void and distils a span of elite individuals, ranked
///   by descending fitness, into the state of the source.
/// - `ck.influence(t, rng, space)` returns void and biases the traits `t` in place.
///
/// `BeliefSpace` calls `update` once per generation and `influence` for each candidate
/// that the belief space influences. `influence` is const, so applying knowledge never
/// changes it. The unit tests check the five sources of this file against the concept.
/// `BeliefSpace` does not constrain its pack with it.
///
/// \tparam K     Type to test.
/// \tparam Space Search space type passed to both calls.
/// \tparam Rng   Random engine type passed to `influence`.
template <class K, class Space, class Rng>
concept KnowledgeSource = requires(K k,
                                   const K ck,
                                   std::span<const Individual> elite,
                                   const Space& sp,
                                   std::span<double> t,
                                   Rng& rng) {
    { k.update(elite, sp) } -> std::same_as<void>;
    { ck.influence(t, rng, sp) } -> std::same_as<void>;
};

/// Normative knowledge, the interval that the elite spans on each trait.
///
/// `update` replaces the intervals with [min, max] of the elite on each trait. `influence`
/// picks one trait at random and redraws it uniformly inside its interval. When the
/// interval has no width (the elite agrees on that trait, or no elite member has it), the
/// draw uses the box range of the trait instead.
class NormativeKnowledge {
    std::vector<double> lo_;   ///< Smallest elite value of each trait.
    std::vector<double> hi_;   ///< Largest elite value of each trait.
    bool initialised_ = false; ///< Whether the last `update` saw a non-empty elite.

public:
    /// Replaces the intervals with the range of the elite on each trait.
    ///
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  elite Accepted individuals. Their order does not matter here.
    /// \param  space Search space, which gives the number of traits.
    template <class Space>
    void update(std::span<const Individual> elite, const Space& space)
    {
        const std::size_t dim = space.num_traits();
        lo_.assign(dim, std::numeric_limits<double>::infinity());
        hi_.assign(dim, -std::numeric_limits<double>::infinity());
        for (const Individual& ind : elite) {
            const std::size_t n = std::min(dim, ind.traits.size());
            for (std::size_t i = 0; i < n; ++i) {
                lo_[i] = std::min(lo_[i], ind.traits[i]);
                hi_[i] = std::max(hi_[i], ind.traits[i]);
            }
        }
        initialised_ = !elite.empty();
    }

    /// Redraws one trait, picked at random, uniformly inside its elite interval.
    ///
    /// Does nothing before an `update` with a non-empty elite or for an empty trait vector.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  t     Traits of the candidate, modified in place.
    /// \param  rng   Random engine.
    /// \param  space Search space, whose bounds replace an interval without width.
    /// \pre `t.size() ≤ space.num_traits()`. Assumed, not checked.
    template <class Rng, class Space>
    void influence(std::span<double> t, Rng& rng, const Space& space) const
    {
        if (!initialised_ || t.empty())
            return;
        std::uniform_int_distribution<std::size_t> pick(0, t.size() - 1);
        const std::size_t i = pick(rng);
        double a = (i < lo_.size()) ? lo_[i] : space.lower(i);
        double b = (i < hi_.size()) ? hi_[i] : space.upper(i);
        if (!(b > a)) {
            a = space.lower(i);
            b = space.upper(i);
        }
        std::uniform_real_distribution<double> dist(a, b);
        t[i] = dist(rng);
    }
};

/// Situational knowledge, the fittest individual that any elite has held so far.
///
/// `update` keeps the exemplar across generations and replaces it only when an elite
/// member is strictly fitter. `influence` picks one trait at random and moves it halfway
/// toward the exemplar, plus a Gaussian step whose standard deviation is a quarter of the
/// box width of that trait (1 when the width is not positive).
///
/// tᵢ ← tᵢ + ½(bᵢ − tᵢ) + N(0, σ²), σ = ¼(hiᵢ − loᵢ), with b the exemplar
class SituationalKnowledge {
    std::vector<double> best_; ///< Traits of the exemplar.
    /// Fitness of the exemplar. −∞ until an elite member replaces it.
    double best_fitness_ = -std::numeric_limits<double>::infinity();
    bool has_best_ = false; ///< Whether an exemplar exists.

public:
    /// Replaces the exemplar with the fittest elite member if that member is strictly fitter.
    ///
    /// \tparam Space Type that models `SearchSpace`. The space is not used.
    /// \param  elite Accepted individuals. Their order does not matter here.
    template <class Space>
    void update(std::span<const Individual> elite, const Space& /*space*/)
    {
        for (const Individual& ind : elite) {
            if (ind.fitness > best_fitness_) {
                best_fitness_ = ind.fitness;
                best_ = ind.traits;
                has_best_ = true;
            }
        }
    }

    /// Moves one trait, picked at random, halfway toward the exemplar plus a Gaussian step.
    ///
    /// Does nothing before an exemplar exists, for an empty trait vector, or when the
    /// picked trait is beyond the exemplar's length.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  t     Traits of the candidate, modified in place. They may leave the box.
    /// \param  rng   Random engine.
    /// \param  space Search space that gives the width of each trait.
    /// \pre `t.size() ≤ space.num_traits()`. Assumed, not checked.
    template <class Rng, class Space>
    void influence(std::span<double> t, Rng& rng, const Space& space) const
    {
        if (!has_best_ || t.empty())
            return;
        std::uniform_int_distribution<std::size_t> pick(0, t.size() - 1);
        const std::size_t i = pick(rng);
        if (i >= best_.size())
            return;
        const double reach = space.upper(i) - space.lower(i);
        std::normal_distribution<double> step(0.0, (reach > 0.0) ? 0.25 * reach : 1.0);
        t[i] += 0.5 * (best_[i] - t[i]) + step(rng);
    }
};

/// Domain knowledge, the fitness-weighted centroid of the elite.
///
/// The weight of an elite member is its fitness normalized to [0, 1] within the elite,
/// plus 0.1 so that the least fit member still counts. The weights do not change under a
/// positive affine change of the fitness. When all members have the same fitness every
/// weight is 1 and the centroid is the plain mean. `influence` picks one trait at random
/// and moves it toward the centroid by a uniform random fraction of the distance.
///
/// wₖ = (fₖ − f_min)/(f_max − f_min) + 0.1,  cᵢ = Σₖ wₖ·xₖᵢ / Σₖ wₖ
///
/// tᵢ ← tᵢ + U(0, 1)·(cᵢ − tᵢ)
class DomainKnowledge {
    std::vector<double> centroid_; ///< Weighted centroid c of the elite, one entry per trait.
    bool initialised_ = false;     ///< Whether the last `update` saw a non-empty elite.

public:
    /// Replaces the centroid with the fitness-weighted centroid of the elite.
    ///
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  elite Accepted individuals. Their order does not matter here.
    /// \param  space Search space, which gives the number of traits.
    /// \pre The elite fitness values are finite. Assumed, not checked.
    template <class Space>
    void update(std::span<const Individual> elite, const Space& space)
    {
        const std::size_t dim = space.num_traits();
        centroid_.assign(dim, 0.0);
        if (elite.empty()) {
            initialised_ = false;
            return;
        }
        double fmin = elite.front().fitness, fmax = fmin;
        for (const Individual& ind : elite) {
            fmin = std::min(fmin, ind.fitness);
            fmax = std::max(fmax, ind.fitness);
        }
        const double span = fmax - fmin;
        double wsum = 0.0;
        for (const Individual& ind : elite) {
            const double w = (span > 0.0) ? (ind.fitness - fmin) / span + 0.1 : 1.0;
            wsum += w;
            const std::size_t n = std::min(dim, ind.traits.size());
            for (std::size_t i = 0; i < n; ++i)
                centroid_[i] += w * ind.traits[i];
        }
        for (double& c : centroid_)
            c /= wsum;
        initialised_ = true;
    }

    /// Moves one trait, picked at random, toward the centroid by a random fraction.
    ///
    /// Does nothing before an `update` with a non-empty elite, for an empty trait vector,
    /// or when the picked trait is beyond the centroid's length.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`. The space is not used.
    /// \param  t     Traits of the candidate, modified in place.
    /// \param  rng   Random engine.
    template <class Rng, class Space>
    void influence(std::span<double> t, Rng& rng, const Space& /*space*/) const
    {
        if (!initialised_ || t.empty())
            return;
        std::uniform_int_distribution<std::size_t> pick(0, t.size() - 1);
        const std::size_t i = pick(rng);
        if (i >= centroid_.size())
            return;
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        t[i] += unit(rng) * (centroid_[i] - t[i]);
    }
};

/// History knowledge, the trend of the generation-best traits over a sliding window.
///
/// `update` appends the first elite member, the best of the generation, to a window of
/// the most recent `window` generation bests and sets the trend to the mean displacement
/// per generation between the first and the last entry of the window. `influence` picks
/// one trait at random and steps it along the trend by a uniform random fraction. A trend
/// exists only once the window holds two entries, so a window of 1 never influences. The
/// source is meant for landscapes whose optimum drifts or that are deceptive.
///
/// dᵢ = (x_{last,i} − x_{first,i}) / (m − 1), with m the number of entries in the window
///
/// tᵢ ← tᵢ + U(0, 1)·dᵢ
class HistoryKnowledge {
    std::deque<std::vector<double>> recent_; ///< Recent generation-best traits, earliest first.
    std::vector<double> trend_;              ///< Mean displacement d per generation of each trait.
    std::size_t window_ = 5;                 ///< Number of generation bests kept [-].
    bool has_trend_ = false;                 ///< Whether the window holds two or more entries.

public:
    /// History knowledge with a window of 5 generation bests.
    HistoryKnowledge() = default;
    /// History knowledge with a given window.
    ///
    /// \param window Number of generation bests kept [-]. A value of 0 becomes 1.
    explicit HistoryKnowledge(std::size_t window) : window_(window ? window : 1) {}

    /// Appends the generation best to the window and recomputes the trend.
    ///
    /// An empty elite leaves the state unchanged.
    ///
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  elite Accepted individuals, ranked by descending fitness.
    /// \param  space Search space, which gives the number of traits.
    /// \pre `elite` is ranked by descending fitness, so its first member is the generation
    ///      best. Assumed, not checked.
    template <class Space>
    void update(std::span<const Individual> elite, const Space& space)
    {
        if (elite.empty())
            return;
        recent_.push_back(elite.front().traits); // ranked: front = generation best
        while (recent_.size() > window_)
            recent_.pop_front();
        const std::size_t dim = space.num_traits();
        trend_.assign(dim, 0.0);
        has_trend_ = recent_.size() >= 2;
        if (!has_trend_)
            return;
        const auto& oldest = recent_.front();
        const auto& newest = recent_.back();
        const std::size_t n = std::min(dim, std::min(oldest.size(), newest.size()));
        const double steps = static_cast<double>(recent_.size() - 1);
        for (std::size_t i = 0; i < n; ++i) {
            trend_[i] = (newest[i] - oldest[i]) / steps;
        }
    }

    /// Steps one trait, picked at random, along the trend by a random fraction.
    ///
    /// Does nothing before a trend exists, for an empty trait vector, or when the picked
    /// trait is beyond the trend's length.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`. The space is not used.
    /// \param  t     Traits of the candidate, modified in place. They may leave the box.
    /// \param  rng   Random engine.
    template <class Rng, class Space>
    void influence(std::span<double> t, Rng& rng, const Space& /*space*/) const
    {
        if (!has_trend_ || t.empty())
            return;
        std::uniform_int_distribution<std::size_t> pick(0, t.size() - 1);
        const std::size_t i = pick(rng);
        if (i >= trend_.size())
            return;
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        t[i] += unit(rng) * trend_[i];
    }
};

/// Topographic knowledge, a rank-weighted histogram of the elite on each trait.
///
/// The box range of each trait is split into `bins` equal cells. `update` rebuilds the
/// histograms from the elite. The member of rank r (0 for the fittest) of an elite of
/// size k adds the weight (k − r)/k to the cell that holds each of its traits, after the
/// trait is clamped into the box. `influence` picks one trait at random and redraws it
/// uniformly inside the cell of largest weight, which exploits the promising region one
/// trait at a time. Both calls skip a trait whose box range has no width.
///
/// w_r = (k − r)/k
class TopographicKnowledge {
    std::size_t bins_ = 10;                   ///< Number of cells per trait [-].
    std::vector<std::vector<double>> counts_; ///< Weight of each cell, indexed [trait][cell].
    bool initialised_ = false;                ///< Whether the last `update` saw an elite.

public:
    /// Topographic knowledge with 10 cells per trait.
    TopographicKnowledge() = default;
    /// Topographic knowledge with a given number of cells per trait.
    ///
    /// \param bins Number of cells per trait [-]. A value of 0 becomes 1.
    explicit TopographicKnowledge(std::size_t bins) : bins_(bins ? bins : 1) {}

    /// Rebuilds the rank-weighted histograms from the elite.
    ///
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  elite Accepted individuals, ranked by descending fitness.
    /// \param  space Search space, which gives the bounds of the cells.
    /// \pre `elite` is ranked by descending fitness. Assumed, not checked.
    template <class Space>
    void update(std::span<const Individual> elite, const Space& space)
    {
        const std::size_t dim = space.num_traits();
        counts_.assign(dim, std::vector<double>(bins_, 0.0));
        if (elite.empty()) {
            initialised_ = false;
            return;
        }
        for (std::size_t r = 0; r < elite.size(); ++r) {
            //  Rank weight: the elite is ranked by descending fitness.
            const double w =
                static_cast<double>(elite.size() - r) / static_cast<double>(elite.size());
            const auto& tr = elite[r].traits;
            const std::size_t n = std::min(dim, tr.size());
            for (std::size_t i = 0; i < n; ++i) {
                const double lo = space.lower(i), hi = space.upper(i);
                if (!(hi > lo))
                    continue;
                double u = (tr[i] - lo) / (hi - lo);
                u = std::clamp(u, 0.0, 1.0);
                auto b = static_cast<std::size_t>(u * static_cast<double>(bins_));
                if (b >= bins_)
                    b = bins_ - 1;
                counts_[i][b] += w;
            }
        }
        initialised_ = true;
    }

    /// Redraws one trait, picked at random, uniformly inside its cell of largest weight.
    ///
    /// A tie goes to the lowest cell. Does nothing before an `update` with a non-empty
    /// elite, for an empty trait vector, when the picked trait is beyond the histograms,
    /// or when its box range has no width.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  t     Traits of the candidate, modified in place.
    /// \param  rng   Random engine.
    /// \param  space Search space, which gives the bounds of the cells.
    template <class Rng, class Space>
    void influence(std::span<double> t, Rng& rng, const Space& space) const
    {
        if (!initialised_ || t.empty())
            return;
        std::uniform_int_distribution<std::size_t> pick(0, t.size() - 1);
        const std::size_t i = pick(rng);
        if (i >= counts_.size())
            return;
        const auto& row = counts_[i];
        const std::size_t bbest = static_cast<std::size_t>(
            std::distance(row.begin(), std::max_element(row.begin(), row.end())));
        const double lo = space.lower(i), hi = space.upper(i);
        if (!(hi > lo))
            return;
        const double w = (hi - lo) / static_cast<double>(bins_);
        std::uniform_real_distribution<double> dist(lo + static_cast<double>(bbest) * w,
                                                    lo + static_cast<double>(bbest + 1) * w);
        t[i] = dist(rng);
    }
};

} // namespace fall_n::optim
