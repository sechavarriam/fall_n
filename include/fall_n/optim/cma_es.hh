// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once
/// \file
/// `optim::cma_es`, a CMA-ES maximizer over a box of real traits, with its options
/// `CmaEsOptions` and its record `CmaEsResult`. It depends only on the standard library
/// and the concepts of SearchSpace.hh. It shares with `CulturalAlgorithm` the objective,
/// the box, the seeded initial sample and, by default, the evaluation budget, so the two
/// compare on equal terms. The search differs. There is no surviving population,
/// tournament or belief space, only a multivariate Gaussian adapted to each batch ranking.

#include <fall_n/optim/SearchSpace.hh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace fall_n::optim {

/// Options of a CMA-ES run.
///
/// The defaults of `num_initial`, `max_generations`, `seed`, `max_stall` and
/// `target_fitness` equal those of `CulturalOptions`.
struct CmaEsOptions {
    /// Size N of the initial uniform sample [-]. Values below 2 become 2. Set it equal to
    /// `CulturalOptions::num_individuals` so that, with the same seed and engine, the
    /// initial sample is the initial population of the cultural algorithm.
    std::size_t num_initial = 24;
    std::size_t max_generations = 50; ///< Upper bound on the number of generations [-].
    /// Offspring λ per generation [-]. The value 0 selects N − 1, the cost per generation
    /// of the cultural algorithm, whose elite slot is copied without evaluation.
    std::size_t num_offspring = 0;
    /// Initial step size σ₀ as a fraction of the side of the normalized unit box [-]. A
    /// value that is not positive selects 0.3.
    double sigma_fraction = 0.3;
    std::uint64_t seed = 0xC0FFEEULL; ///< Seed of the random engine.
    /// Generations in a row without strict improvement of the best fitness that end the run
    /// [-]. The value 0 disables the test.
    std::size_t max_stall = 0;
    /// Best fitness at which the run ends. The default +∞ disables the test.
    double target_fitness = std::numeric_limits<double>::infinity();
};

/// Record of a CMA-ES run.
///
/// The record does not use `Individual` or `Result`, so CMA-ES does not depend on the
/// cultural-algorithm types. A caller that wants to reuse the output code of the cultural
/// algorithm translates it. The three histories have one entry per generation run,
/// aligned index by index.
struct CmaEsResult {
    /// Traits of the best point evaluated, bit for bit the vector passed to the objective.
    std::vector<double> best_traits{};
    /// Fitness of `best_traits`, after a non-finite value is mapped to the lowest finite
    /// double. −∞ when the space has no traits.
    double best_fitness = -std::numeric_limits<double>::infinity();
    std::size_t num_generations = 0;            ///< Generations run [-], the history length.
    std::vector<double> best_fitness_history{}; ///< Best fitness so far after each generation.
    /// Mean fitness over the best so far, after the update of the generation, and the λ
    /// offspring of that generation. With λ = N − 1 it averages as many values as the
    /// cultural algorithm's mean over its elite and N − 1 children.
    std::vector<double> mean_fitness_history{};
    /// Traits of the best point so far after each generation.
    std::vector<std::vector<double>> best_traits_history{};
};

namespace detail {

/// Eigenpairs of a small dense symmetric matrix by cyclic Jacobi rotations.
///
/// Each sweep visits every pair p < q and applies the rotation J that zeroes a_pq. The
/// sweeps stop when the sum of squares of the upper off-diagonal entries falls to 1e−30,
/// or after 100 sweeps [GolubVanLoan2013_MatrixComputations]. Entries with
/// |a_pq| < 1e−300 are skipped. The method suits the small matrices of CMA-ES, with
/// about ten traits.
///
/// A ← JᵀAJ, with J = [[c, s], [−s, c]] in the (p, q) plane
///
/// θ = (a_qq − a_pp)/(2·a_pq), t = sign(θ)/(|θ| + √(θ² + 1)), c = 1/√(t² + 1), s = t·c
///
/// \param a     Symmetric n × n matrix in row-major storage. Overwritten with the rotated
///              matrix, which is close to diagonal on return.
/// \param n     Order of the matrix [-].
/// \param eval  Receives the n eigenvalues, unsorted.
/// \param evec  Receives the eigenvectors as the columns of an n × n row-major matrix.
///              Column i belongs to `eval[i]`.
/// \pre `a.size() == n·n` and `a` is symmetric. Assumed, not checked.
inline void jacobi_eigenpairs(std::vector<double>& a,
                              std::size_t n,
                              std::vector<double>& eval,
                              std::vector<double>& evec)
{
    evec.assign(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        evec[i * n + i] = 1.0;
    }

    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if (off <= 1e-30) {
            break;
        }

        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                if (std::abs(apq) < 1e-300) {
                    continue;
                }
                const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                const double t = ((theta >= 0.0) ? 1.0 : -1.0) /
                                 (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                //  A <- J^T A J with J = [[c, s], [-s, c]] in the (p, q) plane.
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
    for (std::size_t i = 0; i < n; ++i) {
        eval[i] = a[i * n + i];
    }
}

} // namespace detail

/// Maximizes an objective over a box with the (μ/μ_w, λ) CMA-ES and cumulative step-size control.
///
/// CMA-ES runs its own loop rather than plugging into `CulturalAlgorithm` as a population
/// model. A `PopulationModel` sees only the const calls `propose` and `vary` and never the
/// fitness of what it proposed, while CMA-ES keeps state across generations and updates
/// it after ranking a whole batch.
///
/// The state lives in normalized coordinates zᵢ = (xᵢ − loᵢ)/(hiᵢ − loᵢ), the unit cube,
/// so one σ₀ fits every trait and no trait dominates the initial covariance through a
/// larger physical range. A trait with hiᵢ = loᵢ uses a range of 1 and stays pinned by the
/// clamp of the space. A run proceeds as follows.
/// 1. Draw N = max(2, `num_initial`) points with `space.sample(rng)` from an engine seeded
///    with `seed`, clamp and evaluate them. With the same engine type, seed and N, these
///    are bit for bit the initial population of `CulturalAlgorithm::maximize`.
/// 2. Set the mean m to the weighted recombination of the μ best points of that sample
///    (of the whole sample, with renormalized weights, when μ > N), σ to
///    σ₀ = `sigma_fraction` and C to the identity.
/// 3. Each generation, decompose C = B·D²·Bᵀ with `detail::jacobi_eigenpairs`, flooring
///    the eigenvalues at 1e−14 times the largest, and draw λ candidates
///    z = m + σ·B·D·ξ with ξ ~ N(0, I). Each candidate is mapped to the box, clamped,
///    mapped back and evaluated. The repaired point, not the drawn one, enters the
///    update, so the mean stays inside the box.
/// 4. Rank the batch, recombine the μ = max(1, ⌊λ/2⌋) best into the next mean, and update
///    the evolution paths, the covariance (rank one plus rank μ) and σ.
/// 5. Carry the best point so far without evaluating it again, which keeps
///    `best_fitness_history` non-decreasing, record the histories, and stop at
///    `max_generations`, when the best fitness reaches `target_fitness`, or after
///    `max_stall` generations without strict improvement.
///
/// A non-finite fitness is mapped to the lowest finite double before ranking, because a
/// NaN breaks the strict weak ordering that the sort needs. `CulturalAlgorithm` has no
/// such guard. A run of G generations costs N + G·λ evaluations, which equals the cost
/// of the cultural algorithm when λ = N − 1. With n traits, z_{i:λ} the i-th best
/// candidate of the batch and yᵢ = (z_{i:λ} − m)/σ, the update is the following.
///
/// wᵢ ∝ ln(μ + ½) − ln(i) for i = 1, …, μ, Σwᵢ = 1, μ_eff = 1/Σwᵢ²
///
/// c_c = (4 + μ_eff/n)/(n + 4 + 2μ_eff/n), c_σ = (μ_eff + 2)/(n + μ_eff + 5)
///
/// c₁ = 2/((n + 1.3)² + μ_eff), c_μ = min(1 − c₁, 2(μ_eff − 2 + 1/μ_eff)/((n + 2)² + μ_eff))
///
/// d_σ = 1 + 2·max(0, √((μ_eff − 1)/(n + 1)) − 1) + c_σ, χ_n = √n·(1 − 1/(4n) + 1/(21n²))
///
/// m′ = Σᵢ wᵢ·z_{i:λ}, y_w = (m′ − m)/σ
///
/// p_σ ← (1 − c_σ)·p_σ + √(c_σ(2 − c_σ)μ_eff)·C^{−1/2}·y_w
///
/// h_σ = [‖p_σ‖ / √(1 − (1 − c_σ)^{2g}) / χ_n < 1.4 + 2/(n + 1)], g the generation from 1
///
/// p_c ← (1 − c_c)·p_c + h_σ·√(c_c(2 − c_c)μ_eff)·y_w
///
/// C ← (1 − c₁ − c_μ + c₁δ)·C + c₁·p_c·p_cᵀ + c_μ·Σᵢ wᵢ·yᵢ·yᵢᵀ, δ = (1 − h_σ)·c_c(2 − c_c)
///
/// σ ← σ·exp((c_σ/d_σ)(‖p_σ‖/χ_n − 1)), clamped to [1e−14, 1e6]
///
/// \tparam Space     Type that models `SearchSpace`. Its bounds define the normalization.
/// \tparam Function Callable type that models `Objective`.
/// \tparam Rng       Random engine constructible from a `std::uint64_t` seed.
/// \param  space     Search space of the traits.
/// \param  cfg       Options of the run.
/// \param  objective Fitness to maximize, called once per evaluation with clamped traits.
/// \return The record of the run. A space with no traits returns an empty record without
///         evaluating the objective.
/// \note An exception from the objective reaches the caller and ends the run without
///       a record.
template <SearchSpace Space, Objective Function, class Rng = std::mt19937_64>
[[nodiscard]] CmaEsResult cma_es(const Space& space, CmaEsOptions cfg, Function&& objective)
{
    const std::size_t n = space.num_traits();
    CmaEsResult result;
    if (n == 0) {
        return result;
    }

    const std::size_t n_init = (cfg.num_initial < 2) ? 2 : cfg.num_initial;
    const std::size_t lam =
        (cfg.num_offspring > 0) ? cfg.num_offspring : ((n_init > 1) ? n_init - 1 : 1);
    const std::size_t mu = std::max<std::size_t>(1, lam / 2);

    //  Logarithmic recombination weights and their variance-effective mass mueff.
    std::vector<double> w(mu, 0.0);
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < mu; ++i) {
            w[i] = std::log(static_cast<double>(mu) + 0.5) - std::log(static_cast<double>(i) + 1.0);
            sum += w[i];
        }
        for (double& wi : w) {
            wi /= sum;
        }
    }
    double w2 = 0.0;
    for (const double wi : w) {
        w2 += wi * wi;
    }
    const double mueff = 1.0 / w2;

    const double dn = static_cast<double>(n);
    const double cc = (4.0 + mueff / dn) / (dn + 4.0 + 2.0 * mueff / dn);
    const double cs = (mueff + 2.0) / (dn + mueff + 5.0);
    const double c1 = 2.0 / ((dn + 1.3) * (dn + 1.3) + mueff);
    const double cmu =
        std::min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((dn + 2.0) * (dn + 2.0) + mueff));
    const double damps =
        1.0 + 2.0 * std::max(0.0, std::sqrt((mueff - 1.0) / (dn + 1.0)) - 1.0) + cs;
    const double chiN = std::sqrt(dn) * (1.0 - 1.0 / (4.0 * dn) + 1.0 / (21.0 * dn * dn));

    //  Scales of the box. A degenerate trait (lo == hi) uses a range of 1 and stays
    //  pinned by the clamp of the space.
    std::vector<double> lo(n), reach(n);
    for (std::size_t i = 0; i < n; ++i) {
        lo[i] = space.lower(i);
        const double r = space.upper(i) - space.lower(i);
        reach[i] = (r > 0.0) ? r : 1.0;
    }

    Rng rng(cfg.seed);

    //  A non-finite fitness (a candidate that makes the simulation diverge) breaks the
    //  strict weak ordering that std::sort needs, so it is mapped to the lowest finite
    //  double before ranking. CulturalAlgorithm has no such guard.
    auto finite_or_worst = [](double f) {
        return std::isfinite(f) ? f : -std::numeric_limits<double>::max();
    };

    //  Evaluation, normalized -> physical -> clamp -> objective. It overwrites z with
    //  the repaired point, because that point enters the recombination, and leaves in
    //  `x_out` the physical point that was evaluated. x_out is kept as is rather than
    //  rebuilt from z later, because the round trip through the normalization is not
    //  exact in floating point and the reported best must be the evaluated point bit
    //  for bit.
    auto evaluate = [&](std::span<double> z, std::vector<double>& x_out) -> double {
        x_out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            x_out[i] = lo[i] + z[i] * reach[i];
        }
        space.clamp(std::span<double>(x_out));
        for (std::size_t i = 0; i < n; ++i) {
            z[i] = (x_out[i] - lo[i]) / reach[i];
        }
        return finite_or_worst(static_cast<double>(objective(std::span<const double>(x_out))));
    };

    //  Initial sample, the same as the cultural algorithm's for the same seed. Same
    //  engine, same seed, the same n_init calls to space.sample(rng), and the same clamp
    //  before evaluation.
    std::vector<std::vector<double>> init_z, init_x;
    std::vector<double> init_f;
    init_z.reserve(n_init);
    init_x.reserve(n_init);
    init_f.reserve(n_init);
    for (std::size_t k = 0; k < n_init; ++k) {
        std::vector<double> x = space.sample(rng);
        x.resize(n);
        space.clamp(std::span<double>(x));
        const double f =
            finite_or_worst(static_cast<double>(objective(std::span<const double>(x))));
        std::vector<double> z(n);
        for (std::size_t i = 0; i < n; ++i) {
            z[i] = (x[i] - lo[i]) / reach[i];
        }
        init_z.push_back(std::move(z));
        init_x.push_back(std::move(x));
        init_f.push_back(f);
    }

    std::vector<std::size_t> order(n_init);
    for (std::size_t i = 0; i < n_init; ++i) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return init_f[a] > init_f[b]; });

    result.best_traits = init_x[order[0]];
    result.best_fitness = init_f[order[0]];

    //  Initial mean, the weighted recombination of the mu best points of the uniform
    //  sample with the logarithmic weights of the loop. When mu exceeds n_init, the
    //  whole sample is used and its weights are renormalized.
    std::vector<double> m(n, 0.0);
    {
        const std::size_t mu0 = std::min(mu, n_init);
        double wsum = 0.0;
        for (std::size_t i = 0; i < mu0; ++i) {
            wsum += w[i];
        }
        for (std::size_t i = 0; i < mu0; ++i) {
            const double wi = w[i] / wsum;
            for (std::size_t j = 0; j < n; ++j) {
                m[j] += wi * init_z[order[i]][j];
            }
        }
    }

    double sigma = (cfg.sigma_fraction > 0.0) ? cfg.sigma_fraction : 0.3;
    std::vector<double> pc(n, 0.0), ps(n, 0.0);
    std::vector<double> C(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        C[i * n + i] = 1.0;
    }
    std::vector<double> B(n * n, 0.0), D(n, 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        B[i * n + i] = 1.0;
    }

    std::size_t stall = 0;
    std::size_t gen = 0;

    std::vector<std::vector<double>> zs(lam, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> xs(lam, std::vector<double>(n, 0.0));
    std::vector<double> fs(lam, 0.0);
    std::vector<std::size_t> rank(lam, 0);

    for (; gen < cfg.max_generations; ++gen) {
        //  Eigendecomposition C = B D^2 B^T.
        {
            std::vector<double> a = C;
            std::vector<double> ev;
            detail::jacobi_eigenpairs(a, n, ev, B);
            double ev_max = 0.0;
            for (const double e : ev) {
                ev_max = std::max(ev_max, e);
            }
            if (!(ev_max > 0.0)) {
                ev_max = 1.0;
            }
            //  Condition-number cap of 1e14, which keeps a collapsed direction from
            //  producing NaN in C^{-1/2}.
            const double ev_min = ev_max * 1e-14;
            for (std::size_t i = 0; i < n; ++i) {
                D[i] = std::sqrt(std::max(ev[i], ev_min));
            }
        }

        //  Sampling of the batch.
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
            for (std::size_t i = 0; i < n; ++i) {
                zs[k][i] = m[i] + sigma * y[i];
            }
            fs[k] = evaluate(std::span<double>(zs[k]), xs[k]); // repairs zs[k]
        }

        for (std::size_t k = 0; k < lam; ++k) {
            rank[k] = k;
        }
        std::stable_sort(rank.begin(), rank.end(),
                         [&](std::size_t a, std::size_t b) { return fs[a] > fs[b]; });

        //  Recombination of the mu best into the next mean.
        const std::vector<double> m_prior = m;
        std::fill(m.begin(), m.end(), 0.0);
        for (std::size_t i = 0; i < mu; ++i) {
            const auto& zi = zs[rank[i]];
            for (std::size_t j = 0; j < n; ++j) {
                m[j] += w[i] * zi[j];
            }
        }

        std::vector<double> yw(n, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            yw[j] = (m[j] - m_prior[j]) / sigma;
        }

        //  Evolution path of the step size, ps = (1 - cs) ps + sqrt(...) C^{-1/2} yw.
        {
            std::vector<double> bt(n, 0.0); // D^{-1} .* B^T yw
            for (std::size_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    acc += B[j * n + i] * yw[j];
                }
                bt[i] = acc / D[i];
            }
            std::vector<double> cinv(n, 0.0); // B * (D^{-1} .* B^T yw)
            for (std::size_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    acc += B[i * n + j] * bt[j];
                }
                cinv[i] = acc;
            }
            const double f = std::sqrt(cs * (2.0 - cs) * mueff);
            for (std::size_t i = 0; i < n; ++i) {
                ps[i] = (1.0 - cs) * ps[i] + f * cinv[i];
            }
        }

        double ps_norm = 0.0;
        for (const double v : ps) {
            ps_norm += v * v;
        }
        ps_norm = std::sqrt(ps_norm);

        const double gg = static_cast<double>(gen) + 1.0;
        const double denom = std::sqrt(1.0 - std::pow(1.0 - cs, 2.0 * gg));
        const bool hsig = (denom > 0.0) && (ps_norm / denom / chiN) < (1.4 + 2.0 / (dn + 1.0));

        {
            const double f = hsig ? std::sqrt(cc * (2.0 - cc) * mueff) : 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                pc[i] = (1.0 - cc) * pc[i] + f * yw[i];
            }
        }

        //  Covariance update, rank one plus rank mu.
        {
            const double delta = hsig ? 0.0 : cc * (2.0 - cc);
            const double keep = 1.0 - c1 - cmu + c1 * delta;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                    C[i * n + j] = keep * C[i * n + j] + c1 * pc[i] * pc[j];
                }
            }
            for (std::size_t r = 0; r < mu; ++r) {
                const auto& zi = zs[rank[r]];
                for (std::size_t i = 0; i < n; ++i) {
                    const double yi = (zi[i] - m_prior[i]) / sigma;
                    for (std::size_t j = 0; j < n; ++j) {
                        const double yj = (zi[j] - m_prior[j]) / sigma;
                        C[i * n + j] += cmu * w[r] * yi * yj;
                    }
                }
            }
            //  Explicit symmetrization. Floating-point accumulation leaves asymmetries
            //  of a few ulps, which the Jacobi sweeps amplify.
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    const double s = 0.5 * (C[i * n + j] + C[j * n + i]);
                    C[i * n + j] = s;
                    C[j * n + i] = s;
                }
            }
        }

        //  Step-size control.
        sigma *= std::exp((cs / damps) * (ps_norm / chiN - 1.0));
        if (!std::isfinite(sigma) || sigma > 1e6) {
            sigma = 1e6;
        }
        if (sigma < 1e-14) {
            sigma = 1e-14;
        }

        //  Record. The best point so far is carried without evaluating it again, the
        //  analogue of the elite slot of the cultural algorithm. It costs no evaluation
        //  and keeps best_fitness_history non-decreasing.
        const std::size_t kbest = rank[0];
        if (fs[kbest] > result.best_fitness) {
            result.best_fitness = fs[kbest];
            result.best_traits = xs[kbest];
            stall = 0;
        } else {
            ++stall;
        }

        result.best_fitness_history.push_back(result.best_fitness);
        //  Mean over {best so far, after this update} U {lambda offspring}, the same size
        //  as the cultural algorithm's mean over {elite} U {pop - 1 children}.
        double fsum = result.best_fitness;
        for (const double f : fs) {
            fsum += f;
        }
        result.mean_fitness_history.push_back(fsum / static_cast<double>(lam + 1));
        result.best_traits_history.push_back(result.best_traits);

        if (result.best_fitness >= cfg.target_fitness) {
            ++gen;
            break;
        }
        if (cfg.max_stall > 0 && stall >= cfg.max_stall) {
            ++gen;
            break;
        }
    }

    result.num_generations = gen;
    return result;
}

} // namespace fall_n::optim
