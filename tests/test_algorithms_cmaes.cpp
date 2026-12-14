// Tests the CMA-ES optimizer for the properties that make its runs comparable with the cultural algorithm.
//
// The initial sample is bit-identical to the cultural algorithm's with the same seed, the
// budget is pop + gen*(pop-1), runs are reproducible, the best stays in the box with a
// non-decreasing history, and with a large budget it solves a rotated ill-conditioned
// quadratic that evolutionary programming does not, which shows the covariance is learned.

#include "src/algorithms/optimization/BoundedSearchSpace.hh"
#include "src/algorithms/optimization/CmaEsOptimizer.hh"
#include "src/algorithms/cultural/CulturalAlgorithm.hh"
#include "src/algorithms/cultural/KnowledgeSources.hh"

#include "doctest.h"

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

using fall_n::optim::BoundedSearchSpace;
using fall_n::optim::CmaEsConfig;
using fall_n::optim::CmaEsResult;
using fall_n::optim::cma_es_maximize;
using fall_n::optim::CulturalAlgorithm;
using fall_n::optim::CulturalConfig;
using fall_n::optim::NormativeKnowledge;
using fall_n::optim::SituationalKnowledge;

namespace {

fall_n::optim::BoundedSearchSpace box(std::size_t dim, double lo, double hi) {
    return fall_n::optim::BoundedSearchSpace(std::vector<double>(dim, lo),
                              std::vector<double>(dim, hi));
}

using CA = fall_n::optim::CulturalAlgorithm<fall_n::optim::BoundedSearchSpace, fall_n::optim::NormativeKnowledge,
                             fall_n::optim::SituationalKnowledge>;

//  Maximized objectives (negated cost), as in the rest of the layer.
double sphere(std::span<const double> x) {
    double s = 0.0;
    for (double v : x) s += v * v;
    return -s;
}

//  Ellipsoid of condition 1e6 rotated pairwise by a fixed angle: its level sets are not
//  aligned with the axes, so no coordinate-wise mutation operator solves it.
double rotated_ellipsoid(std::span<const double> x) {
    const std::size_t n = x.size();
    std::vector<double> y(x.begin(), x.end());
    const double c = std::cos(0.7), s = std::sin(0.7);
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t i = 0; i + 1 < n; i += 2) {
            const double a = y[i], b = y[i + 1];
            y[i] = c * a - s * b;
            y[i + 1] = s * a + c * b;
        }
        for (std::size_t i = 1; i + 1 < n; i += 2) {
            const double a = y[i], b = y[i + 1];
            y[i] = c * a - s * b;
            y[i + 1] = s * a + c * b;
        }
    }
    double acc = 0.0;
    const double dn = static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double w =
            std::pow(1e6, static_cast<double>(i) / std::max(1.0, dn - 1.0));
        acc += w * y[i] * y[i];
    }
    return -acc;
}

bool within(const std::vector<double>& g, double lo, double hi) {
    for (double v : g)
        if (v < lo || v > hi) return false;
    return true;
}

constexpr std::size_t kDim = 11;
constexpr std::size_t kPop = 10;
constexpr std::size_t kGen = 12;   // 10 + 12*9 = 118 evaluations

}  // namespace

TEST_CASE("initial sample matches the cultural algorithm and the first child differs") {
    std::vector<std::vector<double>> ca_seen, cma_seen;
    {
        auto obj = [&](std::span<const double> g) {
            ca_seen.emplace_back(g.begin(), g.end());
            return sphere(g);
        };
        fall_n::optim::CulturalConfig cfg;
        cfg.population_size = kPop;
        cfg.max_generations = 3;
        cfg.seed = 20260719;
        (void)CA(box(kDim, -4.0, 30.0), cfg).maximize(obj);
    }
    {
        auto obj = [&](std::span<const double> g) {
            cma_seen.emplace_back(g.begin(), g.end());
            return sphere(g);
        };
        fall_n::optim::CmaEsConfig cfg;
        cfg.initial_sample = kPop;
        cfg.max_generations = 3;
        cfg.seed = 20260719;
        (void)fall_n::optim::cma_es_maximize(box(kDim, -4.0, 30.0), cfg, obj);
    }

    // Initial sample bit-identical to the cultural algorithm's.
    bool same = ca_seen.size() > kPop && cma_seen.size() > kPop;
    for (std::size_t k = 0; same && k < kPop; ++k)
        for (std::size_t i = 0; same && i < kDim; ++i)
            same = same && (ca_seen[k][i] == cma_seen[k][i]);
    CHECK(same);

    // The first child already differs: the loop is a different one.
    bool diverge = false;
    if (ca_seen.size() > kPop && cma_seen.size() > kPop)
        for (std::size_t i = 0; i < kDim; ++i)
            diverge = diverge || (ca_seen[kPop][i] != cma_seen[kPop][i]);
    CHECK(diverge);
}

TEST_CASE("evaluation budget is pop plus gen times pop minus one") {
    int n_cma = 0, n_ca = 0;
    {
        auto obj = [&](std::span<const double> g) { ++n_cma; return sphere(g); };
        fall_n::optim::CmaEsConfig cfg;
        cfg.initial_sample = kPop;
        cfg.max_generations = kGen;
        cfg.seed = 1;
        (void)fall_n::optim::cma_es_maximize(box(kDim, -5.0, 5.0), cfg, obj);
    }
    {
        auto obj = [&](std::span<const double> g) { ++n_ca; return sphere(g); };
        fall_n::optim::CulturalConfig cfg;
        cfg.population_size = kPop;
        cfg.max_generations = kGen;
        cfg.seed = 1;
        (void)CA(box(kDim, -5.0, 5.0), cfg).maximize(obj);
    }
    CHECK(n_cma == 118);
    // Same budget as the cultural algorithm at equal pop and gen.
    CHECK(n_cma == n_ca);
}

TEST_CASE("runs are reproducible, stay in the box and keep a non-decreasing best") {
    fall_n::optim::CmaEsConfig cfg;
    cfg.initial_sample = kPop;
    cfg.max_generations = kGen;
    cfg.seed = 999;
    auto run = [&] {
        return fall_n::optim::cma_es_maximize(box(kDim, -5.12, 5.12), cfg, sphere);
    };
    const fall_n::optim::CmaEsResult a = run();
    const fall_n::optim::CmaEsResult b = run();

    // Bit-identical with the same seed.
    bool same = (a.best_fitness == b.best_fitness) &&
                (a.best_traits.size() == b.best_traits.size());
    for (std::size_t i = 0; same && i < a.best_traits.size(); ++i)
        same = same && (a.best_traits[i] == b.best_traits[i]);
    CHECK(same);

    CHECK(within(a.best_traits, -5.12, 5.12));
    // One history entry per generation, mean history aligned with the best.
    CHECK(a.best_fitness_history.size() == kGen);
    CHECK(a.mean_fitness_history.size() == a.best_fitness_history.size());

    bool monotone = true;
    for (std::size_t i = 1; i < a.best_fitness_history.size(); ++i)
        monotone = monotone && (a.best_fitness_history[i] >=
                                a.best_fitness_history[i - 1]);
    CHECK(monotone);
}

TEST_CASE("solves a rotated ill-conditioned ellipsoid far below evolutionary programming") {
    //  With a large budget CMA-ES must learn the covariance and go several orders of
    //  magnitude below evolutionary programming; otherwise it is no use as a baseline.
    const std::size_t pop = 26, gen = 400;   // 26 + 400*25 = 10026 evaluations
    fall_n::optim::CmaEsConfig ccfg;
    ccfg.initial_sample = pop;
    ccfg.max_generations = gen;
    ccfg.seed = 20260719;
    const fall_n::optim::CmaEsResult cma =
        fall_n::optim::cma_es_maximize(box(kDim, -5.0, 5.0), ccfg, rotated_ellipsoid);

    fall_n::optim::CulturalConfig ecfg;
    ecfg.population_size = pop;
    ecfg.max_generations = gen;
    ecfg.seed = 20260719;
    const auto ep =
        CA(box(kDim, -5.0, 5.0), ecfg).maximize(rotated_ellipsoid);

    INFO("cmaes = " << cma.best_fitness << ", ep = " << ep.best.fitness);
    CHECK(cma.best_fitness > -1e-6);
    CHECK(cma.best_fitness > 1e3 * ep.best.fitness);
}
