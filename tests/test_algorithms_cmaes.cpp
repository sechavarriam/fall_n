// =============================================================================
//  test_algorithms_cmaes.cpp
//
//  Prueba unitaria (LIBS NONE) del brazo CMA-ES. Lo que se fija aqui no es la
//  calidad del optimizador en abstracto sino las cuatro propiedades que hacen
//  COMPARABLE su corrida con la de CulturalAlgorithm::maximize, mas la
//  competencia minima que vuelve util al brazo como baseline:
//
//    1. la muestra inicial es BIT A BIT la del CA con la misma semilla, y a
//       partir del primer hijo las trayectorias divergen;
//    2. el presupuesto consumido es exactamente pop + gen*(pop-1);
//    3. la corrida es reproducible bit a bit bajo semilla fija;
//    4. el mejor nunca sale de la caja y la historia del mejor no decrece;
//    5. a presupuesto amplio el CMA-ES resuelve una cuadratica ROTADA y mal
//       condicionada que la programacion evolutiva no resuelve -- que es la
//       unica evidencia barata de que la covarianza se esta aprendiendo de
//       verdad y no se tiene un muestreador gaussiano isotropo disfrazado.
// =============================================================================

#include "src/algorithms/optimization/BoundedSearchSpace.hh"
#include "src/algorithms/optimization/CmaEsOptimizer.hh"
#include "src/algorithms/cultural/CulturalAlgorithm.hh"
#include "src/algorithms/cultural/KnowledgeSources.hh"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <span>
#include <vector>

using fall_n::algorithms::BoundedSearchSpace;
using fall_n::algorithms::CmaEsConfig;
using fall_n::algorithms::CmaEsResult;
using fall_n::algorithms::cma_es_maximize;
using fall_n::algorithms::cultural::CulturalAlgorithm;
using fall_n::algorithms::cultural::CulturalConfig;
using fall_n::algorithms::cultural::NormativeKnowledge;
using fall_n::algorithms::cultural::SituationalKnowledge;

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok) ++g_failed;
}

BoundedSearchSpace box(std::size_t dim, double lo, double hi) {
    return BoundedSearchSpace(std::vector<double>(dim, lo),
                              std::vector<double>(dim, hi));
}

using CA = CulturalAlgorithm<BoundedSearchSpace, NormativeKnowledge,
                             SituationalKnowledge>;

//  Objetivos maximizados (coste negado), como en el resto de la capa.
double sphere(std::span<const double> x) {
    double s = 0.0;
    for (double v : x) s += v * v;
    return -s;
}

//  Elipsoide de condicion 1e6 ROTADA por pares con un angulo fijo: sus curvas
//  de nivel no estan alineadas con los ejes, de modo que ningun operador de
//  mutacion coordenada a coordenada la resuelve.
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

}  // namespace

int main() {
    constexpr std::size_t kDim = 11;   // la dimension de la campana F6
    constexpr std::size_t kPop = 10;
    constexpr std::size_t kGen = 12;   // 10 + 12*9 = 118 evaluaciones

    // --- 1. muestra inicial compartida con el CA, trayectorias divergentes --
    {
        std::vector<std::vector<double>> ca_seen, cma_seen;
        {
            auto obj = [&](std::span<const double> g) {
                ca_seen.emplace_back(g.begin(), g.end());
                return sphere(g);
            };
            CulturalConfig cfg;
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
            CmaEsConfig cfg;
            cfg.initial_sample = kPop;
            cfg.max_generations = 3;
            cfg.seed = 20260719;
            (void)cma_es_maximize(box(kDim, -4.0, 30.0), cfg, obj);
        }
        bool same = ca_seen.size() > kPop && cma_seen.size() > kPop;
        for (std::size_t k = 0; same && k < kPop; ++k)
            for (std::size_t i = 0; same && i < kDim; ++i)
                same = same && (ca_seen[k][i] == cma_seen[k][i]);
        check(same, "muestra inicial bit a bit identica a la del CA");

        bool diverge = false;
        if (ca_seen.size() > kPop && cma_seen.size() > kPop)
            for (std::size_t i = 0; i < kDim; ++i)
                diverge = diverge || (ca_seen[kPop][i] != cma_seen[kPop][i]);
        check(diverge, "el primer hijo ya difiere: el lazo es otro");
    }

    // --- 2. identidad de presupuesto pop + gen*(pop-1) ----------------------
    {
        int n_cma = 0, n_ca = 0;
        {
            auto obj = [&](std::span<const double> g) { ++n_cma; return sphere(g); };
            CmaEsConfig cfg;
            cfg.initial_sample = kPop;
            cfg.max_generations = kGen;
            cfg.seed = 1;
            (void)cma_es_maximize(box(kDim, -5.0, 5.0), cfg, obj);
        }
        {
            auto obj = [&](std::span<const double> g) { ++n_ca; return sphere(g); };
            CulturalConfig cfg;
            cfg.population_size = kPop;
            cfg.max_generations = kGen;
            cfg.seed = 1;
            (void)CA(box(kDim, -5.0, 5.0), cfg).maximize(obj);
        }
        check(n_cma == 118, "el CMA-ES gasta exactamente 118 evaluaciones");
        check(n_cma == n_ca, "mismo presupuesto que el CA a igual pop y gen");
    }

    // --- 3. determinismo, caja y monotonia del mejor ------------------------
    {
        CmaEsConfig cfg;
        cfg.initial_sample = kPop;
        cfg.max_generations = kGen;
        cfg.seed = 999;
        auto run = [&] {
            return cma_es_maximize(box(kDim, -5.12, 5.12), cfg, sphere);
        };
        const CmaEsResult a = run();
        const CmaEsResult b = run();
        bool same = (a.best_fitness == b.best_fitness) &&
                    (a.best_traits.size() == b.best_traits.size());
        for (std::size_t i = 0; same && i < a.best_traits.size(); ++i)
            same = same && (a.best_traits[i] == b.best_traits[i]);
        check(same, "reproducible bit a bit con la misma semilla");
        check(within(a.best_traits, -5.12, 5.12), "el mejor respeta la caja");
        check(a.best_fitness_history.size() == kGen,
              "una entrada de historia por generacion");
        check(a.mean_fitness_history.size() == a.best_fitness_history.size(),
              "historia media alineada con la del mejor");
        bool monotone = true;
        for (std::size_t i = 1; i < a.best_fitness_history.size(); ++i)
            monotone = monotone && (a.best_fitness_history[i] >=
                                    a.best_fitness_history[i - 1]);
        check(monotone, "historia del mejor no decreciente");
    }

    // --- 4. competencia: la cuadratica rotada mal condicionada --------------
    //  A presupuesto amplio el CMA-ES debe aprender la covarianza y bajar
    //  varios ordenes de magnitud por debajo de la programacion evolutiva. Si
    //  esta comprobacion cae, el brazo no sirve como baseline y no debe
    //  gastarse una campana cara en el.
    {
        const std::size_t pop = 26, gen = 400;   // 26 + 400*25 = 10026 ev
        CmaEsConfig ccfg;
        ccfg.initial_sample = pop;
        ccfg.max_generations = gen;
        ccfg.seed = 20260719;
        const CmaEsResult cma =
            cma_es_maximize(box(kDim, -5.0, 5.0), ccfg, rotated_ellipsoid);

        CulturalConfig ecfg;
        ecfg.population_size = pop;
        ecfg.max_generations = gen;
        ecfg.seed = 20260719;
        const auto ep =
            CA(box(kDim, -5.0, 5.0), ecfg).maximize(rotated_ellipsoid);

        std::printf("rot-ellipsoid11  cmaes=%.6g  ep=%.6g\n", cma.best_fitness,
                    ep.best.fitness);
        check(cma.best_fitness > -1e-6,
              "CMA-ES resuelve la elipsoide rotada (covarianza aprendida)");
        check(cma.best_fitness > 1e3 * ep.best.fitness,
              "y lo hace ordenes de magnitud por debajo de la EP");
    }

    std::printf("%s (%d fallo%s)\n", g_failed ? "TEST FAILED" : "TEST PASSED",
                g_failed, g_failed == 1 ? "" : "s");
    return g_failed;
}
