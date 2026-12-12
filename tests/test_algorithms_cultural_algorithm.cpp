// Tests for the Cultural Algorithm: concept conformance, convergence on standard
// benchmarks, box respect and bit-for-bit determinism under a fixed seed.

#include "src/algorithms/optimization/BoundedSearchSpace.hh"
#include "src/algorithms/cultural/CulturalAlgorithm.hh"
#include "src/algorithms/cultural/KnowledgeSources.hh"

#include "doctest.h"

#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

using fall_n::algorithms::BoundedSearchSpace;
using fall_n::algorithms::cultural::CulturalAlgorithm;
using fall_n::algorithms::cultural::CulturalConfig;
using fall_n::algorithms::cultural::CulturalResult;
using fall_n::algorithms::cultural::DomainKnowledge;
using fall_n::algorithms::cultural::EvolutionaryProgrammingModel;
using fall_n::algorithms::cultural::GeneticRecombinationModel;
using fall_n::algorithms::cultural::HistoryKnowledge;
using fall_n::algorithms::cultural::UniformRandomModel;
using fall_n::algorithms::cultural::NormativeKnowledge;
using fall_n::algorithms::cultural::SituationalKnowledge;
using fall_n::algorithms::cultural::TopographicKnowledge;

// --- concept conformance (checked with concrete types) -----------------------
namespace {
using fall_n::algorithms::cultural::KnowledgeSource;
using fall_n::algorithms::cultural::PopulationModel;
static_assert(KnowledgeSource<NormativeKnowledge, BoundedSearchSpace, std::mt19937_64>,
              "NormativeKnowledge must model KnowledgeSource");
static_assert(KnowledgeSource<SituationalKnowledge, BoundedSearchSpace, std::mt19937_64>,
              "SituationalKnowledge must model KnowledgeSource");
static_assert(KnowledgeSource<DomainKnowledge, BoundedSearchSpace, std::mt19937_64>,
              "DomainKnowledge must model KnowledgeSource");
static_assert(KnowledgeSource<HistoryKnowledge, BoundedSearchSpace, std::mt19937_64>,
              "HistoryKnowledge must model KnowledgeSource");
static_assert(KnowledgeSource<TopographicKnowledge, BoundedSearchSpace, std::mt19937_64>,
              "TopographicKnowledge must model KnowledgeSource");
static_assert(PopulationModel<EvolutionaryProgrammingModel, BoundedSearchSpace,
                              std::mt19937_64>,
              "EvolutionaryProgrammingModel must model PopulationModel");
static_assert(PopulationModel<GeneticRecombinationModel, BoundedSearchSpace,
                              std::mt19937_64>,
              "GeneticRecombinationModel must model PopulationModel");
static_assert(PopulationModel<UniformRandomModel, BoundedSearchSpace,
                              std::mt19937_64>,
              "UniformRandomModel must model PopulationModel");

BoundedSearchSpace box(std::size_t dim, double lo, double hi) {
    return BoundedSearchSpace(std::vector<double>(dim, lo),
                              std::vector<double>(dim, hi));
}

using CA = CulturalAlgorithm<BoundedSearchSpace, NormativeKnowledge, SituationalKnowledge>;

// Objectives: maximised, so each returns the negated cost.
double sphere(std::span<const double> x) {
    double s = 0.0;
    for (double v : x) s += v * v;
    return -s;
}
double rosenbrock2(std::span<const double> x) {
    const double a = 1.0 - x[0];
    const double b = x[1] - x[0] * x[0];
    return -(a * a + 100.0 * b * b);
}
double rastrigin(std::span<const double> x) {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double A = 10.0;
    double s = A * static_cast<double>(x.size());
    for (double v : x) s += v * v - A * std::cos(2.0 * kPi * v);
    return -s;
}

bool within(const std::vector<double>& g, double lo, double hi) {
    for (double v : g) if (v < lo || v > hi) return false;
    return true;
}
}  // namespace

TEST_CASE("sphere in five dimensions converges near the optimum") {
    CulturalConfig cfg;
    cfg.population_size = 40;
    cfg.max_generations = 300;
    cfg.seed = 12345;
    CA ca(box(5, -5.0, 5.0), cfg);
    const CulturalResult r = ca.maximize(sphere);
    INFO("best fitness = " << r.best.fitness << ", generations = " << r.generations);
    CHECK(r.best.fitness > -1e-2);
    CHECK(within(r.best.traits, -5.0, 5.0));
    CHECK(!r.best_fitness_history.empty());
    // the mean and traits histories are aligned with the best history
    CHECK(r.mean_fitness_history.size() == r.best_fitness_history.size());
    CHECK(r.best_traits_history.size() == r.best_fitness_history.size());
    // elitism => monotonically non-decreasing best history
    bool monotone = true;
    for (std::size_t i = 1; i < r.best_fitness_history.size(); ++i)
        monotone = monotone &&
                   (r.best_fitness_history[i] >= r.best_fitness_history[i - 1]);
    CHECK(monotone);
    // the population mean can never exceed the best-so-far it feeds
    bool mean_bounded = true;
    for (std::size_t i = 0; i < r.mean_fitness_history.size(); ++i)
        mean_bounded = mean_bounded &&
                       (r.mean_fitness_history[i] <=
                        r.best_fitness_history[i] + 1e-12);
    CHECK(mean_bounded);
}

TEST_CASE("Rosenbrock in two dimensions descends the curved valley") {
    CulturalConfig cfg;
    cfg.population_size = 40;
    cfg.max_generations = 500;
    cfg.seed = 777;
    CA ca(box(2, -5.0, 5.0), cfg);
    const CulturalResult r = ca.maximize(rosenbrock2);
    INFO("best fitness = " << r.best.fitness);
    CHECK(r.best.fitness > -0.1);
    CHECK(within(r.best.traits, -5.0, 5.0));
}

TEST_CASE("Rastrigin in five dimensions improves markedly over random") {
    CulturalConfig cfg;
    cfg.population_size = 60;
    cfg.max_generations = 500;
    cfg.seed = 2024;
    CA ca(box(5, -5.12, 5.12), cfg);
    const CulturalResult r = ca.maximize(rastrigin);
    INFO("best fitness = " << r.best.fitness);
    // random start averages ~ -50; a working CA gets well below that.
    CHECK(r.best.fitness > -8.0);
    CHECK(within(r.best.traits, -5.12, 5.12));
}

TEST_CASE("five-source belief space matches the two-source quality") {
    using CA5 = CulturalAlgorithm<BoundedSearchSpace, NormativeKnowledge,
                                  SituationalKnowledge, DomainKnowledge,
                                  HistoryKnowledge, TopographicKnowledge>;
    CulturalConfig cfg;
    cfg.population_size = 60;
    cfg.max_generations = 500;
    cfg.seed = 2024;
    CA5 ca(box(5, -5.12, 5.12), cfg);
    const CulturalResult r = ca.maximize(rastrigin);
    INFO("best fitness = " << r.best.fitness);
    CHECK(r.best.fitness > -8.0);
    CHECK(within(r.best.traits, -5.12, 5.12));
}

TEST_CASE("genetic recombination population model converges on the sphere") {
    // Swapping the population-space model keeps the belief space untouched.
    CulturalConfig cfg;
    cfg.population_size = 40;
    cfg.max_generations = 300;
    cfg.seed = 12345;
    CA ca(box(5, -5.0, 5.0), cfg);
    const CulturalResult r =
        ca.maximize(sphere, GeneticRecombinationModel{});
    INFO("best fitness = " << r.best.fitness);
    // Same threshold as the curved-valley benchmark: the check is that this
    // model converges, not that BLX-alpha matches the final polish rate of
    // evolutionary programming on a quadratic.
    CHECK(r.best.fitness > -0.1);
    CHECK(within(r.best.traits, -5.0, 5.0));
}

TEST_CASE("identical seeds give bit-identical results") {
    CulturalConfig cfg;
    cfg.population_size = 30;
    cfg.max_generations = 120;
    cfg.seed = 999;
    auto run = [&] { return CA(box(4, -3.0, 3.0), cfg).maximize(sphere); };
    const CulturalResult a = run();
    const CulturalResult b = run();
    bool same = a.best.traits.size() == b.best.traits.size() &&
                a.best.fitness == b.best.fitness;
    for (std::size_t i = 0; same && i < a.best.traits.size(); ++i)
        same = same && (a.best.traits[i] == b.best.traits[i]);
    CHECK(same);
}

TEST_CASE("uniform random model is a weaker baseline with the same budget") {
    // The random model satisfies the same contract as the other two, stays
    // inside the box and, with the belief space switched off, searches worse
    // than evolutionary programming on a smooth problem.
    CulturalConfig cfg;
    cfg.population_size = 20;
    cfg.max_generations = 60;
    cfg.seed = 4242;

    // Random search needs the belief space silent, otherwise part of the
    // offspring is steered and the run is no longer a baseline.
    CulturalConfig rnd_cfg = cfg;
    rnd_cfg.influence_probability = 0.0;
    const CulturalResult rnd =
        CA(box(5, -5.0, 5.0), rnd_cfg).maximize(sphere,
                                                UniformRandomModel{});
    const CulturalResult ep = CA(box(5, -5.0, 5.0), cfg).maximize(sphere);

    INFO("random best = " << rnd.best.fitness << ", EP best = " << ep.best.fitness);
    CHECK(within(rnd.best.traits, -5.0, 5.0));
    CHECK(rnd.best.fitness < ep.best.fitness);

    // Same population and generations give the same evaluation count
    // whatever the model, so fitness compares without normalising cost.
    CHECK(rnd.generations == ep.generations);

    // Determinism, same requirement as the other two models.
    auto run_rnd = [&] {
        return CA(box(4, -3.0, 3.0), rnd_cfg).maximize(sphere,
                                                       UniformRandomModel{});
    };
    const CulturalResult a = run_rnd();
    const CulturalResult b = run_rnd();
    CHECK(a.best.fitness == b.best.fitness);
}
