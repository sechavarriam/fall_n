// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once
/// \file
/// `optim::BeliefSpace`, the belief space of the cultural algorithm, and its acceptance
/// policy `optim::TopFraction`. The belief space holds a compile-time pack of knowledge
/// sources and the acceptance policy that selects which individuals feed them
/// [Reynolds1994_CulturalAlgorithms].

#include <fall_n/optim/Individual.hh>

#include <cstddef>
#include <span>
#include <tuple>

namespace fall_n::optim {

/// Acceptance policy that admits the best `fraction` of a ranked population to the elite.
///
/// The elite holds at least one individual whenever the population is not empty.
struct TopFraction {
    double fraction = 0.25; ///< Share of the population accepted [-]. The default is a quarter.

    /// Number of individuals accepted from a population of a given size.
    ///
    /// k = min(N, max(1, ⌊fraction·N⌋)) for N > 0, and k = 0 for N = 0
    ///
    /// \param population_size Number N of ranked individuals [-].
    /// \return The elite size k [-].
    /// \pre `fraction ≥ 0`. Assumed, not checked.
    [[nodiscard]] std::size_t num_accepted(std::size_t population_size) const noexcept
    {
        if (population_size == 0)
            return 0;
        auto k = static_cast<std::size_t>(fraction * static_cast<double>(population_size));
        if (k < 1)
            k = 1;
        if (k > population_size)
            k = population_size;
        return k;
    }
};

/// Belief space of a cultural algorithm, a pack of knowledge sources fed by an elite.
///
/// Each generation, `accept` passes the elite of the ranked population to every source,
/// and `influence` lets every source bias the traits of a candidate, in the order of the
/// pack [Reynolds1994_CulturalAlgorithms] [ReynoldsPeng2004_KnowledgeSources].
///
/// \tparam KnowledgeSources Default-constructible types that model `KnowledgeSource`. The
///                          pack is not checked against the concept here.
template <class... KnowledgeSources>
class BeliefSpace {
    std::tuple<KnowledgeSources...> sources_{}; ///< State of each knowledge source.
    TopFraction acceptance_{};                  ///< Policy that sizes the elite.

public:
    /// Belief space with default sources that accepts the best quarter.
    BeliefSpace() = default;
    /// Belief space with default sources and a given acceptance policy.
    ///
    /// \param acceptance Policy that sizes the elite.
    explicit BeliefSpace(TopFraction acceptance) : acceptance_(acceptance) {}

    /// Updates every knowledge source from the elite of a ranked population.
    ///
    /// The elite is the first `num_accepted(ranked.size())` individuals of `ranked`.
    ///
    /// \tparam Space  Type that models `SearchSpace`.
    /// \param  ranked Population sorted by descending fitness.
    /// \param  space  Search space of the traits.
    /// \pre `ranked` is sorted by descending fitness. Assumed, not checked.
    template <class Space>
    void accept(std::span<const Individual> ranked, const Space& space)
    {
        const std::size_t k = acceptance_.num_accepted(ranked.size());
        const std::span<const Individual> elite = ranked.subspan(0, k);
        std::apply([&](auto&... src) { (src.update(elite, space), ...); }, sources_);
    }

    /// Lets every knowledge source bias the traits of a candidate, in the order of the pack.
    ///
    /// The traits are not clamped here, so they may leave the box.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  t     Traits of the candidate, modified in place.
    /// \param  rng   Random engine.
    /// \param  space Search space of the traits.
    template <class Rng, class Space>
    void influence(std::span<double> t, Rng& rng, const Space& space) const
    {
        std::apply([&](const auto&... src) { (src.influence(t, rng, space), ...); }, sources_);
    }
};

} // namespace fall_n::optim
