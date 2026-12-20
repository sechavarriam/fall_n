// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the CMA-ES optimizer for the properties that make its runs comparable with the cultural algorithm.
//
// The initial sample is bit-identical to the cultural algorithm's with the same seed, the
// budget is pop + gen*(pop-1), runs are reproducible, the best stays in the box with a
// non-decreasing history, and with a large budget it solves a rotated ill-conditioned
// quadratic that evolutionary programming does not, which shows the covariance is learned.

#include <fall_n/optim/BoxSpace.hh>
#include <fall_n/optim/cma_es.hh>
#include <fall_n/optim/CulturalAlgorithm.hh>
#include <fall_n/optim/KnowledgeSource.hh>

#include "doctest.h"

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

using fall_n::optim::BoxSpace;
using fall_n::optim::CmaEsOptions;
using fall_n::optim::CmaEsResult;
using fall_n::optim::cma_es;
using fall_n::optim::CulturalAlgorithm;
using fall_n::optim::CulturalOptions;
using fall_n::optim::NormativeKnowledge;
using fall_n::optim::SituationalKnowledge;

namespace {

fall_n::optim::BoxSpace box(std::size_t dim, double lo, double hi)
{
    return fall_n::optim::BoxSpace(std::vector<double>(dim, lo), std::vector<double>(dim, hi));
}

using CA = fall_n::optim::CulturalAlgorithm<fall_n::optim::BoxSpace,
                                            fall_n::optim::NormativeKnowledge,
                                            fall_n::optim::SituationalKnowledge>;

//  Maximized objectives (negated cost), as in the rest of the layer.
double sphere(std::span<const double> x)
{
    double s = 0.0;
    for (double v : x)
        s += v * v;
    return -s;
}

//  Ellipsoid of condition 1e6 rotated pairwise by a fixed angle: its level sets are not
//  aligned with the axes, so no coordinate-wise mutation operator solves it.
double rotated_ellipsoid(std::span<const double> x)
{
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
        const double w = std::pow(1e6, static_cast<double>(i) / std::max(1.0, dn - 1.0));
        acc += w * y[i] * y[i];
    }
    return -acc;
}

bool within(const std::vector<double>& g, double lo, double hi)
{
    for (double v : g)
        if (v < lo || v > hi)
            return false;
    return true;
}

constexpr std::size_t dim = 11;
constexpr std::size_t population = 10;
constexpr std::size_t generations = 12; // 10 + 12*9 = 118 evaluations

} // namespace

TEST_CASE("initial sample matches the cultural algorithm and the first child differs")
{
    std::vector<std::vector<double>> ca_seen, cma_seen;
    {
        auto obj = [&](std::span<const double> g) {
            ca_seen.emplace_back(g.begin(), g.end());
            return sphere(g);
        };
        fall_n::optim::CulturalOptions cfg;
        cfg.num_individuals = population;
        cfg.max_generations = 3;
        cfg.seed = 20260719;
        (void)CA(box(dim, -4.0, 30.0), cfg).maximize(obj);
    }
    {
        auto obj = [&](std::span<const double> g) {
            cma_seen.emplace_back(g.begin(), g.end());
            return sphere(g);
        };
        fall_n::optim::CmaEsOptions cfg;
        cfg.num_initial = population;
        cfg.max_generations = 3;
        cfg.seed = 20260719;
        (void)fall_n::optim::cma_es(box(dim, -4.0, 30.0), cfg, obj);
    }

    // Initial sample bit-identical to the cultural algorithm's.
    bool same = ca_seen.size() > population && cma_seen.size() > population;
    for (std::size_t k = 0; same && k < population; ++k)
        for (std::size_t i = 0; same && i < dim; ++i)
            same = same && (ca_seen[k][i] == cma_seen[k][i]);
    CHECK(same);

    // The first child already differs: the loop is a different one.
    bool diverge = false;
    if (ca_seen.size() > population && cma_seen.size() > population)
        for (std::size_t i = 0; i < dim; ++i)
            diverge = diverge || (ca_seen[population][i] != cma_seen[population][i]);
    CHECK(diverge);
}

TEST_CASE("evaluation budget is pop plus gen times pop minus one")
{
    int n_cma = 0, n_ca = 0;
    {
        auto obj = [&](std::span<const double> g) {
            ++n_cma;
            return sphere(g);
        };
        fall_n::optim::CmaEsOptions cfg;
        cfg.num_initial = population;
        cfg.max_generations = generations;
        cfg.seed = 1;
        (void)fall_n::optim::cma_es(box(dim, -5.0, 5.0), cfg, obj);
    }
    {
        auto obj = [&](std::span<const double> g) {
            ++n_ca;
            return sphere(g);
        };
        fall_n::optim::CulturalOptions cfg;
        cfg.num_individuals = population;
        cfg.max_generations = generations;
        cfg.seed = 1;
        (void)CA(box(dim, -5.0, 5.0), cfg).maximize(obj);
    }
    CHECK(n_cma == 118);
    // Same budget as the cultural algorithm at equal pop and gen.
    CHECK(n_cma == n_ca);
}

TEST_CASE("runs are reproducible, stay in the box and keep a non-decreasing best")
{
    fall_n::optim::CmaEsOptions cfg;
    cfg.num_initial = population;
    cfg.max_generations = generations;
    cfg.seed = 999;
    auto run = [&] { return fall_n::optim::cma_es(box(dim, -5.12, 5.12), cfg, sphere); };
    const fall_n::optim::CmaEsResult a = run();
    const fall_n::optim::CmaEsResult b = run();

    // Bit-identical with the same seed.
    bool same =
        (a.best_fitness == b.best_fitness) && (a.best_traits.size() == b.best_traits.size());
    for (std::size_t i = 0; same && i < a.best_traits.size(); ++i)
        same = same && (a.best_traits[i] == b.best_traits[i]);
    CHECK(same);

    CHECK(within(a.best_traits, -5.12, 5.12));
    // One history entry per generation, mean history aligned with the best.
    CHECK(a.best_fitness_history.size() == generations);
    CHECK(a.mean_fitness_history.size() == a.best_fitness_history.size());

    bool monotone = true;
    for (std::size_t i = 1; i < a.best_fitness_history.size(); ++i)
        monotone = monotone && (a.best_fitness_history[i] >= a.best_fitness_history[i - 1]);
    CHECK(monotone);
}

TEST_CASE("solves a rotated ill-conditioned ellipsoid far below evolutionary programming")
{
    //  With a large budget CMA-ES must learn the covariance and go several orders of
    //  magnitude below evolutionary programming; otherwise it is no use as a baseline.
    const std::size_t pop = 26, gen = 400; // 26 + 400*25 = 10026 evaluations
    fall_n::optim::CmaEsOptions ccfg;
    ccfg.num_initial = pop;
    ccfg.max_generations = gen;
    ccfg.seed = 20260719;
    const fall_n::optim::CmaEsResult cma =
        fall_n::optim::cma_es(box(dim, -5.0, 5.0), ccfg, rotated_ellipsoid);

    fall_n::optim::CulturalOptions ecfg;
    ecfg.num_individuals = pop;
    ecfg.max_generations = gen;
    ecfg.seed = 20260719;
    const auto ep = CA(box(dim, -5.0, 5.0), ecfg).maximize(rotated_ellipsoid);

    INFO("cmaes = " << cma.best_fitness << ", ep = " << ep.best.fitness);
    CHECK(cma.best_fitness > -1e-6);
    CHECK(cma.best_fitness > 1e3 * ep.best.fitness);
}
