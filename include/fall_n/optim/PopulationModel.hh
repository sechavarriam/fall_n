#pragma once
/// \file
/// Population models of the cultural algorithm and the `optim::PopulationModel` concept.
/// The cultural algorithm is a metaheuristic [Reynolds1994_CulturalAlgorithms]. Its
/// population space can host evolutionary programming, a genetic algorithm, an evolution
/// strategy or another substrate while the belief space stays the same. This file
/// provides `EvolutionaryProgramming` (the default), `GeneticRecombination` and the
/// baseline `RandomSearch`.

#include <fall_n/optim/Individual.hh>

#include <cstddef>
#include <random>
#include <span>
#include <vector>
#include <concepts>

namespace fall_n::optim::detail {

/// Binary tournament that draws two individuals with replacement and returns the fitter.
///
/// A tie goes to the first draw.
///
/// \tparam Rng Uniform random bit generator.
/// \param  pop Population to draw from.
/// \param  rng Random engine.
/// \return Reference to the winner, an element of `pop`.
/// \pre `pop` is not empty. Assumed, not checked.
template <class Rng>
[[nodiscard]] const Individual& pick_fitter(std::span<const Individual> pop,
                                                  Rng& rng) {
    std::uniform_int_distribution<std::size_t> pick(0, pop.size() - 1);
    const Individual& a = pop[pick(rng)];
    const Individual& b = pop[pick(rng)];
    return (a.fitness >= b.fitness) ? a : b;
}

/// Adds an independent zero-mean Gaussian step to every trait, scaled by the box width.
///
/// The standard deviation of trait i is `sigma_fraction` times the box width of that
/// trait, or `sigma_fraction` itself when the width is not positive. The result is not
/// clamped, so it may leave the box.
///
/// tᵢ ← tᵢ + N(0, σᵢ²), σᵢ = sigma_fraction·(hiᵢ − loᵢ)
///
/// \tparam Rng            Uniform random bit generator.
/// \tparam Space          Type that models `SearchSpace`.
/// \param  t              Traits, modified in place.
/// \param  sigma_fraction Standard deviation as a fraction of each box width [-].
/// \param  rng            Random engine.
/// \param  space          Search space that gives the widths.
/// \pre `sigma_fraction > 0` and `t.size() ≤ space.num_traits()`. Assumed, not checked.
template <class Rng, class Space>
void perturb(std::span<double> t, double sigma_fraction, Rng& rng,
                           const Space& space) {
    for (std::size_t i = 0; i < t.size(); ++i) {
        const double reach = space.upper(i) - space.lower(i);
        const double sigma = sigma_fraction * ((reach > 0.0) ? reach : 1.0);
        std::normal_distribution<double> step(0.0, sigma);
        t[i] += step(rng);
    }
}

}  // namespace fall_n::optim::detail

namespace fall_n::optim {

/// Population-space model of a cultural algorithm, the source of the traits of each child.
///
/// A type models the concept when a const object `m` supports these calls.
/// - `m.propose(pop, rng)` returns `std::vector<double>`, the traits of a candidate built
///   from the population (parent selection and, if the model uses it, recombination).
/// - `m.vary(t, rng, space)` returns void and applies the model's own variation operator
///   to `t` in place. `CulturalAlgorithm` calls it when the belief space does not
///   influence the candidate.
///
/// Both calls are const, so a model carries no state between generations and never sees
/// the fitness of what it proposed. `CulturalAlgorithm::maximize` requires the concept,
/// and the unit tests check the three models of this file against it.
///
/// \tparam M     Type to test.
/// \tparam Space Search space type passed to `vary`.
/// \tparam Rng   Random engine type passed to both calls.
template <class M, class Space, class Rng>
concept PopulationModel =
    requires(const M m, std::span<const Individual> pop, const Space& sp,
             std::span<double> t, Rng& rng) {
        { m.propose(pop, rng) } -> std::same_as<std::vector<double>>;
        { m.vary(t, rng, sp) }  -> std::same_as<void>;
    };

/// Evolutionary programming model, a binary tournament followed by a Gaussian step.
///
/// `propose` copies the traits of a binary-tournament winner and `vary` adds a Gaussian
/// step to every trait (see `detail::perturb`). This is the classical pairing of a
/// cultural algorithm with evolutionary programming [ChungReynolds1998_CAEP] and the
/// default model of `CulturalAlgorithm::maximize`, which overwrites `sigma_fraction` with
/// `CulturalOptions::sigma_fraction`.
struct EvolutionaryProgramming {
    /// Standard deviation of the step as a fraction of each box width [-].
    double sigma_fraction = 0.1;

    /// Traits of the winner of a binary tournament over the population.
    ///
    /// \tparam Rng Uniform random bit generator.
    /// \param  pop Current population.
    /// \param  rng Random engine.
    /// \return A copy of the winner's traits.
    /// \pre `pop` is not empty. Assumed, not checked.
    template <class Rng>
    [[nodiscard]] std::vector<double> propose(std::span<const Individual> pop,
                                              Rng& rng) const {
        return detail::pick_fitter(pop, rng).traits;
    }

    /// Adds a Gaussian step of relative size `sigma_fraction` to every trait.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  t     Traits, modified in place. They may leave the box.
    /// \param  rng   Random engine.
    /// \param  space Search space that gives the box widths.
    template <class Rng, class Space>
    void vary(std::span<double> t, Rng& rng, const Space& space) const {
        detail::perturb(t, sigma_fraction, rng, space);
    }
};

/// Genetic recombination model, a BLX-α blend of two tournament winners and a Gaussian step.
///
/// `propose` runs two binary tournaments and draws each trait of the child uniformly from
/// the interval that the two parents span, extended on each side by `blend_alpha` times
/// its width. Traits beyond the shorter parent are copied from the first parent. `vary`
/// adds a Gaussian step to every trait (see `detail::perturb`). Neither call clamps.
///
/// cᵢ ~ U(min(aᵢ, bᵢ) − α·|aᵢ − bᵢ|, max(aᵢ, bᵢ) + α·|aᵢ − bᵢ|)
struct GeneticRecombination {
    /// Standard deviation of the step as a fraction of each box width [-].
    double sigma_fraction = 0.05;
    double blend_alpha    = 0.5;   ///< BLX-α extension of the parent interval per side [-].

    /// Child traits blended from the winners of two binary tournaments.
    ///
    /// \tparam Rng Uniform random bit generator.
    /// \param  pop Current population.
    /// \param  rng Random engine.
    /// \return The traits of the child, as many as the first parent has.
    /// \pre `pop` is not empty. Assumed, not checked.
    template <class Rng>
    [[nodiscard]] std::vector<double> propose(std::span<const Individual> pop,
                                              Rng& rng) const {
        const Individual& p1 = detail::pick_fitter(pop, rng);
        const Individual& p2 = detail::pick_fitter(pop, rng);
        std::vector<double> child(p1.traits);
        const std::size_t n = std::min(child.size(), p2.traits.size());
        for (std::size_t i = 0; i < n; ++i) {
            const double a = child[i], b = p2.traits[i];
            const double lo = std::min(a, b), hi = std::max(a, b);
            const double ext = blend_alpha * (hi - lo);
            std::uniform_real_distribution<double> blend(lo - ext, hi + ext);
            child[i] = blend(rng);
        }
        return child;
    }

    /// Adds a Gaussian step of relative size `sigma_fraction` to every trait.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  t     Traits, modified in place. They may leave the box.
    /// \param  rng   Random engine.
    /// \param  space Search space that gives the box widths.
    template <class Rng, class Space>
    void vary(std::span<double> t, Rng& rng, const Space& space) const {
        detail::perturb(t, sigma_fraction, rng, space);
    }
};

/// Random-search baseline that redraws every trait of a child uniformly from the box.
///
/// `propose` copies the traits of a random individual, of which only the count matters,
/// and `vary` overwrites every trait with a uniform draw from its box range, or with the
/// lower bound when hiᵢ ≤ loᵢ. The search therefore keeps no memory of the
/// population. With `CulturalOptions::influence_rate = 0` the cultural loop becomes
/// random search with the same initial sample, elitist slot and evaluations per
/// generation as a cultural run, so the two compare at equal budget. A nonzero rate lets
/// the belief space steer part of the offspring and the run is then no longer a baseline.
/// Setting the rate to zero is up to the caller.
struct RandomSearch {
    /// Traits of an individual drawn uniformly from the population.
    ///
    /// \tparam Rng Uniform random bit generator.
    /// \param  pop Current population.
    /// \param  rng Random engine.
    /// \return A copy of the drawn traits. Only their count survives `vary`.
    /// \pre `pop` is not empty. Assumed, not checked.
    template <class Rng>
    [[nodiscard]] std::vector<double> propose(std::span<const Individual> pop,
                                              Rng& rng) const {
        std::uniform_int_distribution<std::size_t> pick(0, pop.size() - 1);
        return pop[pick(rng)].traits;   // only its size survives vary()
    }

    /// Overwrites every trait with a uniform draw from its box range.
    ///
    /// \tparam Rng   Uniform random bit generator.
    /// \tparam Space Type that models `SearchSpace`.
    /// \param  t     Traits, overwritten in place.
    /// \param  rng   Random engine.
    /// \param  space Search space that gives the bounds.
    /// \pre `t.size() ≤ space.num_traits()`. Assumed, not checked.
    template <class Rng, class Space>
    void vary(std::span<double> t, Rng& rng, const Space& space) const {
        for (std::size_t i = 0; i < t.size(); ++i) {
            const double lo = space.lower(i);
            const double hi = space.upper(i);
            std::uniform_real_distribution<double> draw(lo, hi);
            t[i] = (hi > lo) ? draw(rng) : lo;
        }
    }
};

}  // namespace fall_n::optim
