#ifndef FALL_N_ALGORITHMS_OPTIMIZATION_CMA_ES_OPTIMIZER_HH
#define FALL_N_ALGORITHMS_OPTIMIZATION_CMA_ES_OPTIMIZER_HH
// =============================================================================
//  CmaEsOptimizer.hh  --  src/algorithms/optimization
//
//  CMA-ES (Hansen & Ostermeier) sobre una caja [lo_i, hi_i], SIN dependencias
//  externas: solo la biblioteca estandar y los conceptos de este mismo nivel
//  (SearchSpace, ObjectiveFunction). El objetivo se MAXIMIZA, igual que en el
//  resto de la capa de optimizacion.
//
//  ── Por que vive FUERA del lazo cultural ────────────────────────────────────
//  CulturalAlgorithm::maximize impone un flujo de control fijo: propone un
//  hijo, lo evalua de inmediato y lo empuja a la siguiente poblacion. El
//  modelo de poblacion solo ve `propose(pop, rng)` y `vary(traits, rng,
//  space)`, ambos CONST (PopulationSpace.hh:62-68), y nunca recibe la aptitud
//  de lo que propuso. Un buscador basado en modelo -- CMA-ES, TPE, un proceso
//  gaussiano -- necesita exactamente lo contrario: acumular estado entre
//  generaciones y actualizarlo DESPUES de rankear el lote completo de hijos.
//  No es una limitacion de implementacion sino del contrato: un PopulationModel
//  con estado mutable ni siquiera satisface el concepto.
//
//  La respuesta minima honesta no es abrir el lazo cultural (que obligaria a
//  reescribir un camino ya corrido y publicado) sino poner al lado un lazo
//  distinto que comparte lo que la comparacion exige que sea comun:
//
//    (a) el mismo objetivo (el callable que le pasa quien llama);
//    (b) la misma caja (el mismo SearchSpace);
//    (c) la MISMA muestra inicial derivada de la semilla -- mismo motor
//        std::mt19937_64 sembrado con la misma semilla y las mismas
//        `initial_sample` llamadas a space.sample(rng), de modo que los
//        primeros genomas son bit a bit los del CA (lo verifica
//        tests/test_algorithms_cmaes.cpp);
//    (d) el MISMO presupuesto: initial_sample + generaciones x lambda, con
//        lambda = initial_sample - 1 por defecto. Eso reproduce la identidad
//        pop + gen*(pop-1) del CA -- 10 + 12x9 = 118 en la campana F6 -- que
//        alli nace de que la ranura elitista se copia sin re-evaluar
//        (CulturalAlgorithm.hh:140). Aqui el analogo es el mejor historico:
//        se arrastra en el registro y cuesta cero evaluaciones.
//
//  Lo que NO comparte, y es justamente el punto: la estructura de la busqueda.
//  No hay poblacion que sobreviva, no hay torneo, no hay operador de variacion
//  por individuo, no hay belief space. Hay una gaussiana multivariada cuyo
//  centro, escala y covarianza se adaptan con la informacion de RANGO del lote
//  entero. Es el flujo de control genuinamente distinto que la objecion pide.
//
//  ── Coordenadas normalizadas y restricciones de caja ────────────────────────
//  Todo el estado interno vive en z_i = (x_i - lo_i)/(hi_i - lo_i), es decir en
//  el cubo [0,1]^n, de modo que sigma0 = 0.3 es la eleccion estandar y ninguna
//  coordenada domina la covarianza inicial por tener un rango fisico mayor.
//  La caja se respeta por REPARACION: el candidato se proyecta al cubo, se
//  evalua el punto proyectado y el punto proyectado es el que entra en la
//  actualizacion (no el punto original). Es la variante mas simple defendible;
//  sesga la media hacia el interior cuando el optimo esta en una cara, y esto
//  se dice en el informe en vez de esconderse.
// =============================================================================

#include "src/algorithms/optimization/Concepts.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace fall_n::algorithms {

struct CmaEsConfig {
    //  Tamano de la muestra inicial uniforme. Se elige igual a
    //  CulturalConfig::population_size para que la muestra inicial sea la
    //  misma sucesion de genomas que la del CA con la misma semilla.
    std::size_t   initial_sample   = 24;
    std::size_t   max_generations  = 50;
    //  0 => initial_sample - 1, que es la paridad de presupuesto con el CA
    //  (alli cada generacion cuesta pop-1 porque el elite se copia gratis).
    std::size_t   lambda           = 0;
    //  Desviacion inicial como fraccion del lado de la caja normalizada.
    double        sigma0_frac      = 0.3;
    std::uint64_t seed             = 0xC0FFEEULL;
    std::size_t   stall_generations = 0;   // 0 => desactivado
    double        target_fitness    = std::numeric_limits<double>::infinity();
};

//  Registro de la corrida, deliberadamente independiente de la capa cultural
//  (no arrastra Individual ni CulturalResult: la capa de optimizacion no debe
//  depender de una de sus instanciaciones). Quien llama lo traduce si quiere
//  reutilizar la persistencia del CA.
struct CmaEsResult {
    std::vector<double> best_traits{};
    double              best_fitness = -std::numeric_limits<double>::infinity();
    std::size_t         generations  = 0;
    std::vector<double> best_fitness_history{};
    std::vector<double> mean_fitness_history{};
    std::vector<std::vector<double>> best_traits_history{};
};

namespace detail {

//  Jacobi ciclico para matrices simetricas densas y pequenas (n ~ 11). Devuelve
//  autovalores en `eval` y autovectores por COLUMNAS en `evec`, ambos en
//  almacenamiento fila-mayor de n x n. `a` se destruye.
inline void jacobi_symmetric_eigen(std::vector<double>& a, std::size_t n,
                                   std::vector<double>& eval,
                                   std::vector<double>& evec) {
    evec.assign(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) { evec[i * n + i] = 1.0; }

    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if (off <= 1e-30) { break; }

        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                if (std::abs(apq) < 1e-300) { continue; }
                const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                const double t = ((theta >= 0.0) ? 1.0 : -1.0) /
                                 (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                //  A <- J^T A J con J = [[c, s], [-s, c]] en el plano (p,q).
                for (std::size_t k = 0; k < n; ++k) {
                    const double akp = a[k * n + p];
                    const double akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double apk = a[p * n + k];
                    const double aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = evec[k * n + p];
                    const double vkq = evec[k * n + q];
                    evec[k * n + p] = c * vkp - s * vkq;
                    evec[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    eval.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) { eval[i] = a[i * n + i]; }
}

}  // namespace detail

// -----------------------------------------------------------------------------
//  CMA-ES (mu/mu_w, lambda) con adaptacion de paso por camino acumulado.
//  `objective` se maximiza. El presupuesto consumido es exactamente
//  cfg.initial_sample + cfg.max_generations * lambda salvo parada temprana.
template <SearchSpace Space, ObjectiveFunction Objective,
          class Rng = std::mt19937_64>
[[nodiscard]] CmaEsResult cma_es_maximize(const Space& space, CmaEsConfig cfg,
                                          Objective&& objective) {
    const std::size_t n = space.dimension();
    CmaEsResult result;
    if (n == 0) { return result; }

    const std::size_t n_init = (cfg.initial_sample < 2) ? 2 : cfg.initial_sample;
    const std::size_t lam =
        (cfg.lambda > 0) ? cfg.lambda : ((n_init > 1) ? n_init - 1 : 1);
    const std::size_t mu = std::max<std::size_t>(1, lam / 2);

    //  Pesos logaritmicos de recombinacion y su masa efectiva.
    std::vector<double> w(mu, 0.0);
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < mu; ++i) {
            w[i] = std::log(static_cast<double>(mu) + 0.5) -
                   std::log(static_cast<double>(i) + 1.0);
            sum += w[i];
        }
        for (double& wi : w) { wi /= sum; }
    }
    double w2 = 0.0;
    for (const double wi : w) { w2 += wi * wi; }
    const double mueff = 1.0 / w2;

    const double dn = static_cast<double>(n);
    const double cc = (4.0 + mueff / dn) / (dn + 4.0 + 2.0 * mueff / dn);
    const double cs = (mueff + 2.0) / (dn + mueff + 5.0);
    const double c1 = 2.0 / ((dn + 1.3) * (dn + 1.3) + mueff);
    const double cmu =
        std::min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) /
                               ((dn + 2.0) * (dn + 2.0) + mueff));
    const double damps =
        1.0 + 2.0 * std::max(0.0, std::sqrt((mueff - 1.0) / (dn + 1.0)) - 1.0) + cs;
    const double chiN =
        std::sqrt(dn) * (1.0 - 1.0 / (4.0 * dn) + 1.0 / (21.0 * dn * dn));

    //  Escalas de la caja. Una coordenada degenerada (lo == hi) se trata con
    //  alcance 1 y queda pinchada por el clamp del propio espacio.
    std::vector<double> lo(n), reach(n);
    for (std::size_t i = 0; i < n; ++i) {
        lo[i] = space.lower(i);
        const double r = space.upper(i) - space.lower(i);
        reach[i] = (r > 0.0) ? r : 1.0;
    }

    Rng rng(cfg.seed);

    //  Una aptitud no finita (un candidato que hace divergir el simulador)
    //  rompe el orden debil estricto que exige std::sort, asi que se mapea al
    //  peor valor representable antes de rankear. El CA no tiene esta guarda y
    //  no se le anade: cambiarla moveria sus trazas ya publicadas.
    auto finite_or_worst = [](double f) {
        return std::isfinite(f) ? f : -std::numeric_limits<double>::max();
    };

    //  ── Evaluacion: normalizado -> fisico -> clamp -> objetivo ──────────────
    //  REESCRIBE z con el punto reparado, porque es ese el que entra en la
    //  recombinacion, y deja en `x_out` el punto FISICO que se evaluo. x_out se
    //  guarda tal cual en vez de reconstruirlo despues desde z: el viaje de ida
    //  y vuelta por la normalizacion no es exacto en punto flotante y el mejor
    //  genoma que se reporta tiene que ser, bit a bit, el que se evaluo.
    auto evaluate = [&](std::span<double> z, std::vector<double>& x_out) -> double {
        x_out.resize(n);
        for (std::size_t i = 0; i < n; ++i) { x_out[i] = lo[i] + z[i] * reach[i]; }
        space.clamp(std::span<double>(x_out));
        for (std::size_t i = 0; i < n; ++i) { z[i] = (x_out[i] - lo[i]) / reach[i]; }
        return finite_or_worst(
            static_cast<double>(objective(std::span<const double>(x_out))));
    };

    //  ── Muestra inicial: EXACTAMENTE la del CA con la misma semilla ─────────
    //  Mismo motor, misma semilla, mismas n_init llamadas a space.sample(rng),
    //  y ademas el mismo clamp antes de evaluar.
    std::vector<std::vector<double>> init_z, init_x;
    std::vector<double>              init_f;
    init_z.reserve(n_init);
    init_x.reserve(n_init);
    init_f.reserve(n_init);
    for (std::size_t k = 0; k < n_init; ++k) {
        std::vector<double> x = space.sample(rng);
        x.resize(n);
        space.clamp(std::span<double>(x));
        const double f = finite_or_worst(
            static_cast<double>(objective(std::span<const double>(x))));
        std::vector<double> z(n);
        for (std::size_t i = 0; i < n; ++i) { z[i] = (x[i] - lo[i]) / reach[i]; }
        init_z.push_back(std::move(z));
        init_x.push_back(std::move(x));
        init_f.push_back(f);
    }

    std::vector<std::size_t> order(n_init);
    for (std::size_t i = 0; i < n_init; ++i) { order[i] = i; }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) {
                         return init_f[a] > init_f[b];
                     });

    result.best_traits  = init_x[order[0]];
    result.best_fitness = init_f[order[0]];

    //  Media inicial: recombinacion ponderada de los mu mejores de la muestra
    //  uniforme, con los mismos pesos logaritmicos del lazo. Con mu <= n_init
    //  siempre hay material suficiente.
    std::vector<double> m(n, 0.0);
    {
        const std::size_t mu0 = std::min(mu, n_init);
        double wsum = 0.0;
        for (std::size_t i = 0; i < mu0; ++i) { wsum += w[i]; }
        for (std::size_t i = 0; i < mu0; ++i) {
            const double wi = w[i] / wsum;
            for (std::size_t j = 0; j < n; ++j) {
                m[j] += wi * init_z[order[i]][j];
            }
        }
    }

    double sigma = (cfg.sigma0_frac > 0.0) ? cfg.sigma0_frac : 0.3;
    std::vector<double> pc(n, 0.0), ps(n, 0.0);
    std::vector<double> C(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) { C[i * n + i] = 1.0; }
    std::vector<double> B(n * n, 0.0), D(n, 1.0);
    for (std::size_t i = 0; i < n; ++i) { B[i * n + i] = 1.0; }

    std::size_t stall = 0;
    std::size_t gen   = 0;

    std::vector<std::vector<double>> zs(lam, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> xs(lam, std::vector<double>(n, 0.0));
    std::vector<double>              fs(lam, 0.0);
    std::vector<std::size_t>         rank(lam, 0);

    for (; gen < cfg.max_generations; ++gen) {
        //  --- descomposicion espectral de C -------------------------------
        {
            std::vector<double> a = C;
            std::vector<double> ev;
            detail::jacobi_symmetric_eigen(a, n, ev, B);
            double ev_max = 0.0;
            for (const double e : ev) { ev_max = std::max(ev_max, e); }
            if (!(ev_max > 0.0)) { ev_max = 1.0; }
            //  Cota de condicionamiento: 1e14 es el techo habitual y evita que
            //  una direccion colapsada produzca NaN en C^{-1/2}.
            const double ev_min = ev_max * 1e-14;
            for (std::size_t i = 0; i < n; ++i) {
                D[i] = std::sqrt(std::max(ev[i], ev_min));
            }
        }

        //  --- muestreo del lote -------------------------------------------
        for (std::size_t k = 0; k < lam; ++k) {
            std::vector<double> zn(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                std::normal_distribution<double> gauss(0.0, 1.0);
                zn[i] = gauss(rng);
            }
            //  y = B * (D .* zn)
            std::vector<double> y(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    acc += B[i * n + j] * D[j] * zn[j];
                }
                y[i] = acc;
            }
            for (std::size_t i = 0; i < n; ++i) { zs[k][i] = m[i] + sigma * y[i]; }
            fs[k] = evaluate(std::span<double>(zs[k]), xs[k]);   // repara zs[k]
        }

        for (std::size_t k = 0; k < lam; ++k) { rank[k] = k; }
        std::stable_sort(rank.begin(), rank.end(),
                         [&](std::size_t a, std::size_t b) {
                             return fs[a] > fs[b];
                         });

        //  --- recombinacion -----------------------------------------------
        const std::vector<double> m_old = m;
        std::fill(m.begin(), m.end(), 0.0);
        for (std::size_t i = 0; i < mu; ++i) {
            const auto& zi = zs[rank[i]];
            for (std::size_t j = 0; j < n; ++j) { m[j] += w[i] * zi[j]; }
        }

        std::vector<double> yw(n, 0.0);
        for (std::size_t j = 0; j < n; ++j) { yw[j] = (m[j] - m_old[j]) / sigma; }

        //  --- camino de evolucion del paso: ps += sqrt(...) * C^{-1/2} yw ---
        {
            std::vector<double> bt(n, 0.0);      // B^T yw
            for (std::size_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (std::size_t j = 0; j < n; ++j) { acc += B[j * n + i] * yw[j]; }
                bt[i] = acc / D[i];
            }
            std::vector<double> cinv(n, 0.0);    // B * (D^{-1} .* B^T yw)
            for (std::size_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (std::size_t j = 0; j < n; ++j) { acc += B[i * n + j] * bt[j]; }
                cinv[i] = acc;
            }
            const double f = std::sqrt(cs * (2.0 - cs) * mueff);
            for (std::size_t i = 0; i < n; ++i) {
                ps[i] = (1.0 - cs) * ps[i] + f * cinv[i];
            }
        }

        double ps_norm = 0.0;
        for (const double v : ps) { ps_norm += v * v; }
        ps_norm = std::sqrt(ps_norm);

        const double gg = static_cast<double>(gen) + 1.0;
        const double denom = std::sqrt(1.0 - std::pow(1.0 - cs, 2.0 * gg));
        const bool hsig =
            (denom > 0.0) &&
            (ps_norm / denom / chiN) < (1.4 + 2.0 / (dn + 1.0));

        {
            const double f = hsig ? std::sqrt(cc * (2.0 - cc) * mueff) : 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                pc[i] = (1.0 - cc) * pc[i] + f * yw[i];
            }
        }

        //  --- actualizacion de la covarianza (rango 1 + rango mu) ----------
        {
            const double delta = hsig ? 0.0 : cc * (2.0 - cc);
            const double keep  = 1.0 - c1 - cmu + c1 * delta;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                    C[i * n + j] = keep * C[i * n + j] + c1 * pc[i] * pc[j];
                }
            }
            for (std::size_t r = 0; r < mu; ++r) {
                const auto& zi = zs[rank[r]];
                for (std::size_t i = 0; i < n; ++i) {
                    const double yi = (zi[i] - m_old[i]) / sigma;
                    for (std::size_t j = 0; j < n; ++j) {
                        const double yj = (zi[j] - m_old[j]) / sigma;
                        C[i * n + j] += cmu * w[r] * yi * yj;
                    }
                }
            }
            //  Simetrizacion explicita: la acumulacion en punto flotante
            //  introduce asimetrias de ulp que Jacobi amplifica.
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    const double s = 0.5 * (C[i * n + j] + C[j * n + i]);
                    C[i * n + j] = s;
                    C[j * n + i] = s;
                }
            }
        }

        //  --- control del paso ---------------------------------------------
        sigma *= std::exp((cs / damps) * (ps_norm / chiN - 1.0));
        if (!std::isfinite(sigma) || sigma > 1e6) { sigma = 1e6; }
        if (sigma < 1e-14)                        { sigma = 1e-14; }

        //  --- registro ------------------------------------------------------
        //  El mejor historico se arrastra sin re-evaluar, que es el analogo
        //  exacto de la ranura elitista del CA: cuesta cero evaluaciones y
        //  hace la serie best_fitness_history no decreciente.
        const std::size_t kbest = rank[0];
        if (fs[kbest] > result.best_fitness) {
            result.best_fitness = fs[kbest];
            result.best_traits  = xs[kbest];
            stall = 0;
        } else {
            ++stall;
        }

        result.best_fitness_history.push_back(result.best_fitness);
        //  Media sobre {mejor historico} U {lambda hijos}, que es la misma
        //  cardinalidad y la misma composicion que la media del CA sobre su
        //  poblacion {elite} U {pop-1 hijos}.
        double fsum = result.best_fitness;
        for (const double f : fs) { fsum += f; }
        result.mean_fitness_history.push_back(fsum /
                                              static_cast<double>(lam + 1));
        result.best_traits_history.push_back(result.best_traits);

        if (result.best_fitness >= cfg.target_fitness) { ++gen; break; }
        if (cfg.stall_generations > 0 && stall >= cfg.stall_generations) {
            ++gen;
            break;
        }
    }

    result.generations = gen;
    return result;
}

}  // namespace fall_n::algorithms

#endif  // FALL_N_ALGORITHMS_OPTIMIZATION_CMA_ES_OPTIMIZER_HH
