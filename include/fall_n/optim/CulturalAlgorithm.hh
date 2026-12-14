#pragma once
/// \file
/// `optim::CulturalAlgorithm`, the cultural algorithm of [Reynolds1994_CulturalAlgorithms]
/// over a bounded real search space, with its options `CulturalOptions` and its record
/// `Result`. The population model (PopulationModel.hh) and the knowledge sources of the
/// belief space (KnowledgeSource.hh) are template arguments. No finite element type
/// appears here, so any coupling to an analysis lives in the objective that the caller
/// supplies.

#include <fall_n/optim/SearchSpace.hh>
#include <fall_n/optim/BeliefSpace.hh>
#include <fall_n/optim/Individual.hh>
#include <fall_n/optim/PopulationModel.hh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace fall_n::optim {

/// Options of a cultural-algorithm run.
///
/// With the same engine and seed, `cma_es` run with `CmaEsOptions::num_initial` equal to
/// `num_individuals` draws the same initial sample as this algorithm.
struct CulturalOptions {
    std::size_t   num_individuals      = 24;  ///< Population size N [-]. Values below 2 become 2.
    std::size_t   max_generations      = 50;  ///< Upper bound on the number of generations [-].
    double        acceptance_fraction  = 0.25;  ///< Elite share of the ranked population [-].
    /// Probability that the belief space, rather than the population model, varies a child [-].
    double        influence_rate = 0.6;
    /// Standard deviation of the population model's own variation operator, as a fraction of
    /// each box width [-]. The operator belongs to the population model, not to a genetic
    /// model in particular. `CulturalAlgorithm::maximize` copies it into
    /// `EvolutionaryProgramming::sigma_fraction`, and other models ignore it.
    double        sigma_fraction = 0.1;
    std::uint64_t seed                 = 0xC0FFEEULL;  ///< Seed of the random engine.
    /// Generations in a row without strict improvement of the best fitness that end the run
    /// [-]. The value 0 disables the test.
    std::size_t   max_stall    = 0;
    /// Best fitness at which the run ends. The default +∞ disables the test.
    double        target_fitness       = std::numeric_limits<double>::infinity();
};

/// Record of a cultural-algorithm run.
///
/// The three histories have one entry per generation run, aligned index by index.
struct Result {
    Individual          best{};  ///< Fittest individual evaluated, the initial sample included.
    std::size_t         num_generations = 0;  ///< Generations run [-], the length of each history.
    std::vector<double> best_fitness_history{};  ///< Best fitness so far after each generation.
    /// Mean fitness of the population after each generation, for convergence reports.
    std::vector<double>              mean_fitness_history{};
    /// Traits of the best individual so far after each generation.
    std::vector<std::vector<double>> best_traits_history{};
};

/// Cultural algorithm that maximizes an objective over a bounded real search space.
///
/// A run follows the dual-inheritance loop of [Reynolds1994_CulturalAlgorithms].
/// 1. Draw N = max(2, `num_individuals`) individuals with `space.sample`, clamp and
///    evaluate them.
/// 2. Each generation, rank the population by descending fitness and pass it to
///    `BeliefSpace::accept`, which feeds the elite to the knowledge sources.
/// 3. Fill the next population. Its first slot is the best individual so far, copied
///    without evaluation (elitism). Each further child comes from `PopModel::propose`.
///    With probability `influence_rate` the belief space then biases it, and otherwise
///    `PopModel::vary` varies it. The child is clamped into the box and evaluated.
/// 4. Record the histories, and stop at `max_generations`, when the best fitness reaches
///    `target_fitness`, or after `max_stall` generations without strict improvement.
///
/// A run of G generations costs N + G·(N − 1) evaluations. The random engine is the only
/// source of randomness and is seeded from `CulturalOptions::seed`, so a run is
/// deterministic for a given seed and a deterministic objective. Non-finite fitness
/// values are not filtered, unlike in `cma_es`.
///
/// \tparam Space            Type that models `SearchSpace`.
/// \tparam KnowledgeSources Default-constructible knowledge sources of the belief space,
///                          each modeling `KnowledgeSource`.
template <SearchSpace Space, class... KnowledgeSources>
class CulturalAlgorithm {
    Space          space_;  ///< Search space of the traits.
    CulturalOptions cfg_;   ///< Options of every run.

    /// Individual of largest fitness in a population. A tie goes to the first.
    /// \pre `pop` is not empty. Assumed, not checked.
    [[nodiscard]] static const Individual& fittest(const std::vector<Individual>& pop) {
        return *std::max_element(
            pop.begin(), pop.end(),
            [](const Individual& a, const Individual& b) { return a.fitness < b.fitness; });
    }

public:
    /// Cultural algorithm over a search space with given options.
    ///
    /// \param space Search space of the traits, stored by value.
    /// \param cfg   Options of every run.
    CulturalAlgorithm(Space space, CulturalOptions cfg)
        : space_(std::move(space)), cfg_(cfg) {}

    /// Runs the algorithm and returns the best individual and the per-generation histories.
    ///
    /// When `PopModel` is `EvolutionaryProgramming`, its `sigma_fraction` is overwritten
    /// with `CulturalOptions::sigma_fraction`, also for a model passed explicitly. A model
    /// of any other type is used as passed.
    ///
    /// \tparam Objective Callable type that models `Objective`.
    /// \tparam Rng       Random engine constructible from a `std::uint64_t` seed.
    /// \tparam PopModel  Population model that models `PopulationModel<PopModel, Space, Rng>`.
    /// \param  objective Fitness to maximize, called once per evaluation with clamped traits.
    /// \param  pop_model Population model, copied into the run.
    /// \return The record of the run.
    /// \pre The objective never returns NaN. Assumed, not checked. A NaN breaks the strict
    ///      weak ordering that the ranking sort needs.
    /// \note An exception from the objective reaches the caller and ends the run
    ///       without a record.
    template <Objective Objective,
              class Rng = std::mt19937_64,
              class PopModel = EvolutionaryProgramming>
        requires PopulationModel<PopModel, Space, Rng>
    [[nodiscard]] Result maximize(Objective&& objective,
                                          PopModel pop_model = {}) {
        const std::size_t pop_size = (cfg_.num_individuals < 2) ? 2 : cfg_.num_individuals;

        //  An evolutionary programming model takes its sigma from the options, also when
        //  the caller passes one explicitly. A model of any other type is used as passed.
        if constexpr (std::is_same_v<PopModel, EvolutionaryProgramming>) {
            pop_model.sigma_fraction = cfg_.sigma_fraction;
        }

        Rng rng(cfg_.seed);
        Result result;

        auto evaluate = [&](std::vector<double> traits) -> Individual {
            space_.clamp(std::span<double>(traits));
            const double f =
                static_cast<double>(objective(std::span<const double>(traits)));
            return Individual{std::move(traits), f};
        };

        std::vector<Individual> pop;
        pop.reserve(pop_size);
        for (std::size_t i = 0; i < pop_size; ++i) {
            pop.push_back(evaluate(space_.sample(rng)));
        }

        BeliefSpace<KnowledgeSources...> belief{
            TopFraction{cfg_.acceptance_fraction}};

        Individual best = fittest(pop);
        std::size_t stall = 0;
        std::uniform_real_distribution<double> unit(0.0, 1.0);

        std::size_t gen = 0;
        for (; gen < cfg_.max_generations; ++gen) {
            std::sort(pop.begin(), pop.end(),
                      [](const Individual& a, const Individual& b) {
                          return a.fitness > b.fitness;   // descending
                      });

            belief.accept(std::span<const Individual>(pop), space_);

            std::vector<Individual> next;
            next.reserve(pop_size);
            next.push_back(best);   // elitism
            while (next.size() < pop_size) {
                std::vector<double> child =
                    pop_model.propose(std::span<const Individual>(pop), rng);
                if (unit(rng) < cfg_.influence_rate) {
                    belief.influence(std::span<double>(child), rng, space_);
                } else {
                    pop_model.vary(std::span<double>(child), rng, space_);
                }
                next.push_back(evaluate(std::move(child)));
            }
            pop.swap(next);

            const Individual& gbest = fittest(pop);
            if (gbest.fitness > best.fitness) { best = gbest; stall = 0; }
            else                              { ++stall; }

            result.best_fitness_history.push_back(best.fitness);
            double fitness_sum = 0.0;
            for (const auto& ind : pop) { fitness_sum += ind.fitness; }
            result.mean_fitness_history.push_back(
                fitness_sum / static_cast<double>(pop.size()));
            result.best_traits_history.push_back(best.traits);

            if (best.fitness >= cfg_.target_fitness) { ++gen; break; }
            if (cfg_.max_stall > 0 && stall >= cfg_.max_stall) {
                ++gen;
                break;
            }
        }

        result.best        = best;
        result.num_generations = gen;
        return result;
    }
};

}  // namespace fall_n::optim
