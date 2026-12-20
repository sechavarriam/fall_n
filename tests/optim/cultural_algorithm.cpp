// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the Cultural Algorithm: concept conformance, convergence on standard
// benchmarks, box respect and bit-for-bit determinism under a fixed seed.

#include <fall_n/optim/BoxSpace.hh>
#include <fall_n/optim/CulturalAlgorithm.hh>
#include <fall_n/optim/KnowledgeSource.hh>

#include "doctest.h"

#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

using fall_n::optim::BoxSpace;
using fall_n::optim::CulturalAlgorithm;
using fall_n::optim::CulturalOptions;
using fall_n::optim::Result;
using fall_n::optim::DomainKnowledge;
using fall_n::optim::EvolutionaryProgramming;
using fall_n::optim::GeneticRecombination;
using fall_n::optim::HistoryKnowledge;
using fall_n::optim::RandomSearch;
using fall_n::optim::NormativeKnowledge;
using fall_n::optim::SituationalKnowledge;
using fall_n::optim::TopographicKnowledge;

// --- concept conformance (checked with concrete types) -----------------------
namespace {
using fall_n::optim::KnowledgeSource;
using fall_n::optim::PopulationModel;
static_assert(fall_n::optim::KnowledgeSource<fall_n::optim::NormativeKnowledge,
                                             fall_n::optim::BoxSpace,
                                             std::mt19937_64>,
              "NormativeKnowledge must model KnowledgeSource");
static_assert(fall_n::optim::KnowledgeSource<fall_n::optim::SituationalKnowledge,
                                             fall_n::optim::BoxSpace,
                                             std::mt19937_64>,
              "SituationalKnowledge must model KnowledgeSource");
static_assert(fall_n::optim::KnowledgeSource<fall_n::optim::DomainKnowledge,
                                             fall_n::optim::BoxSpace,
                                             std::mt19937_64>,
              "DomainKnowledge must model KnowledgeSource");
static_assert(fall_n::optim::KnowledgeSource<fall_n::optim::HistoryKnowledge,
                                             fall_n::optim::BoxSpace,
                                             std::mt19937_64>,
              "HistoryKnowledge must model KnowledgeSource");
static_assert(fall_n::optim::KnowledgeSource<fall_n::optim::TopographicKnowledge,
                                             fall_n::optim::BoxSpace,
                                             std::mt19937_64>,
              "TopographicKnowledge must model KnowledgeSource");
static_assert(fall_n::optim::PopulationModel<fall_n::optim::EvolutionaryProgramming,
                                             fall_n::optim::BoxSpace,
                                             std::mt19937_64>,
              "EvolutionaryProgrammingModel must model PopulationModel");
static_assert(fall_n::optim::PopulationModel<fall_n::optim::GeneticRecombination,
                                             fall_n::optim::BoxSpace,
                                             std::mt19937_64>,
              "GeneticRecombinationModel must model PopulationModel");
static_assert(fall_n::optim::PopulationModel<fall_n::optim::RandomSearch,
                                             fall_n::optim::BoxSpace,
                                             std::mt19937_64>,
              "UniformRandomModel must model PopulationModel");

fall_n::optim::BoxSpace box(std::size_t dim, double lo, double hi)
{
    return fall_n::optim::BoxSpace(std::vector<double>(dim, lo), std::vector<double>(dim, hi));
}

using CA = fall_n::optim::CulturalAlgorithm<fall_n::optim::BoxSpace,
                                            fall_n::optim::NormativeKnowledge,
                                            fall_n::optim::SituationalKnowledge>;

// Objectives: maximised, so each returns the negated cost.
double sphere(std::span<const double> x)
{
    double s = 0.0;
    for (double v : x)
        s += v * v;
    return -s;
}
double rosenbrock2(std::span<const double> x)
{
    const double a = 1.0 - x[0];
    const double b = x[1] - x[0] * x[0];
    return -(a * a + 100.0 * b * b);
}
double rastrigin(std::span<const double> x)
{
    constexpr double kPi = 3.14159265358979323846;
    constexpr double A = 10.0;
    double s = A * static_cast<double>(x.size());
    for (double v : x)
        s += v * v - A * std::cos(2.0 * kPi * v);
    return -s;
}

bool within(const std::vector<double>& g, double lo, double hi)
{
    for (double v : g)
        if (v < lo || v > hi)
            return false;
    return true;
}
} // namespace

TEST_CASE("sphere in five dimensions converges near the optimum")
{
    fall_n::optim::CulturalOptions cfg;
    cfg.num_individuals = 40;
    cfg.max_generations = 300;
    cfg.seed = 12345;
    CA ca(box(5, -5.0, 5.0), cfg);
    const fall_n::optim::Result r = ca.maximize(sphere);
    INFO("best fitness = " << r.best.fitness << ", generations = " << r.num_generations);
    CHECK(r.best.fitness > -1e-2);
    CHECK(within(r.best.traits, -5.0, 5.0));
    CHECK(!r.best_fitness_history.empty());
    // the mean and traits histories are aligned with the best history
    CHECK(r.mean_fitness_history.size() == r.best_fitness_history.size());
    CHECK(r.best_traits_history.size() == r.best_fitness_history.size());
    // elitism => monotonically non-decreasing best history
    bool monotone = true;
    for (std::size_t i = 1; i < r.best_fitness_history.size(); ++i)
        monotone = monotone && (r.best_fitness_history[i] >= r.best_fitness_history[i - 1]);
    CHECK(monotone);
    // the population mean can never exceed the best-so-far it feeds
    bool mean_bounded = true;
    for (std::size_t i = 0; i < r.mean_fitness_history.size(); ++i)
        mean_bounded =
            mean_bounded && (r.mean_fitness_history[i] <= r.best_fitness_history[i] + 1e-12);
    CHECK(mean_bounded);
}

TEST_CASE("Rosenbrock in two dimensions descends the curved valley")
{
    fall_n::optim::CulturalOptions cfg;
    cfg.num_individuals = 40;
    cfg.max_generations = 500;
    cfg.seed = 777;
    CA ca(box(2, -5.0, 5.0), cfg);
    const fall_n::optim::Result r = ca.maximize(rosenbrock2);
    INFO("best fitness = " << r.best.fitness);
    CHECK(r.best.fitness > -0.1);
    CHECK(within(r.best.traits, -5.0, 5.0));
}

TEST_CASE("Rastrigin in five dimensions improves markedly over random")
{
    fall_n::optim::CulturalOptions cfg;
    cfg.num_individuals = 60;
    cfg.max_generations = 500;
    cfg.seed = 2024;
    CA ca(box(5, -5.12, 5.12), cfg);
    const fall_n::optim::Result r = ca.maximize(rastrigin);
    INFO("best fitness = " << r.best.fitness);
    // random start averages ~ -50; a working CA gets well below that.
    CHECK(r.best.fitness > -8.0);
    CHECK(within(r.best.traits, -5.12, 5.12));
}

TEST_CASE("five-source belief space matches the two-source quality")
{
    using CA5 = fall_n::optim::CulturalAlgorithm<
        fall_n::optim::BoxSpace, fall_n::optim::NormativeKnowledge,
        fall_n::optim::SituationalKnowledge, fall_n::optim::DomainKnowledge,
        fall_n::optim::HistoryKnowledge, fall_n::optim::TopographicKnowledge>;
    fall_n::optim::CulturalOptions cfg;
    cfg.num_individuals = 60;
    cfg.max_generations = 500;
    cfg.seed = 2024;
    CA5 ca(box(5, -5.12, 5.12), cfg);
    const fall_n::optim::Result r = ca.maximize(rastrigin);
    INFO("best fitness = " << r.best.fitness);
    CHECK(r.best.fitness > -8.0);
    CHECK(within(r.best.traits, -5.12, 5.12));
}

TEST_CASE("genetic recombination population model converges on the sphere")
{
    // Swapping the population-space model keeps the belief space untouched.
    fall_n::optim::CulturalOptions cfg;
    cfg.num_individuals = 40;
    cfg.max_generations = 300;
    cfg.seed = 12345;
    CA ca(box(5, -5.0, 5.0), cfg);
    const fall_n::optim::Result r = ca.maximize(sphere, fall_n::optim::GeneticRecombination{});
    INFO("best fitness = " << r.best.fitness);
    // Same threshold as the curved-valley benchmark: the check is that this
    // model converges, not that BLX-alpha matches the final polish rate of
    // evolutionary programming on a quadratic.
    CHECK(r.best.fitness > -0.1);
    CHECK(within(r.best.traits, -5.0, 5.0));
}

TEST_CASE("identical seeds give bit-identical results")
{
    fall_n::optim::CulturalOptions cfg;
    cfg.num_individuals = 30;
    cfg.max_generations = 120;
    cfg.seed = 999;
    auto run = [&] { return CA(box(4, -3.0, 3.0), cfg).maximize(sphere); };
    const fall_n::optim::Result a = run();
    const fall_n::optim::Result b = run();
    bool same = a.best.traits.size() == b.best.traits.size() && a.best.fitness == b.best.fitness;
    for (std::size_t i = 0; same && i < a.best.traits.size(); ++i)
        same = same && (a.best.traits[i] == b.best.traits[i]);
    CHECK(same);
}

TEST_CASE("uniform random model is a weaker baseline with the same budget")
{
    // The random model satisfies the same contract as the other two, stays
    // inside the box and, with the belief space switched off, searches worse
    // than evolutionary programming on a smooth problem.
    fall_n::optim::CulturalOptions cfg;
    cfg.num_individuals = 20;
    cfg.max_generations = 60;
    cfg.seed = 4242;

    // Random search needs the belief space silent, otherwise part of the
    // offspring is steered and the run is no longer a baseline.
    fall_n::optim::CulturalOptions rnd_cfg = cfg;
    rnd_cfg.influence_rate = 0.0;
    const fall_n::optim::Result rnd =
        CA(box(5, -5.0, 5.0), rnd_cfg).maximize(sphere, fall_n::optim::RandomSearch{});
    const fall_n::optim::Result ep = CA(box(5, -5.0, 5.0), cfg).maximize(sphere);

    INFO("random best = " << rnd.best.fitness << ", EP best = " << ep.best.fitness);
    CHECK(within(rnd.best.traits, -5.0, 5.0));
    CHECK(rnd.best.fitness < ep.best.fitness);

    // Same population and generations give the same evaluation count
    // whatever the model, so fitness compares without normalising cost.
    CHECK(rnd.num_generations == ep.num_generations);

    // Determinism, same requirement as the other two models.
    auto run_rnd = [&] {
        return CA(box(4, -3.0, 3.0), rnd_cfg).maximize(sphere, fall_n::optim::RandomSearch{});
    };
    const fall_n::optim::Result a = run_rnd();
    const fall_n::optim::Result b = run_rnd();
    CHECK(a.best.fitness == b.best.fitness);
}
