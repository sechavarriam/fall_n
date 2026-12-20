// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once
/// \file
/// `optim::BoxSpace`, an axis-aligned box of real traits that models `SearchSpace`.

#include <fall_n/optim/SearchSpace.hh>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace fall_n::optim {

/// Axis-aligned box [lo₀, hi₀] × … × [lo_{d−1}, hi_{d−1}] of real traits.
///
/// It models `SearchSpace`. The bounds are fixed at construction, and a default-constructed
/// box has no traits. The accessors do not check the trait index.
class BoxSpace {
    std::vector<double> lo_; ///< Lower bound of each trait.
    std::vector<double> hi_; ///< Upper bound of each trait.

public:
    /// Box with no traits.
    BoxSpace() = default;

    /// Box with the given bounds.
    ///
    /// \param lower Lower bound of each trait.
    /// \param upper Upper bound of each trait.
    /// \pre `lower.size() == upper.size()`. Checked by `assert` in debug builds.
    /// \pre `lower[i] ≤ upper[i]` for every i. Assumed, not checked.
    BoxSpace(std::vector<double> lower, std::vector<double> upper)
        : lo_(std::move(lower)), hi_(std::move(upper))
    {
        assert(lo_.size() == hi_.size() && "bound vectors must share dimension");
    }

    /// Number of traits d [-].
    [[nodiscard]] std::size_t num_traits() const noexcept { return lo_.size(); }
    /// Lower bound loᵢ of trait `i`.
    /// \pre `i < num_traits()`. Assumed, not checked.
    [[nodiscard]] double lower(std::size_t i) const { return lo_[i]; }
    /// Upper bound hiᵢ of trait `i`.
    /// \pre `i < num_traits()`. Assumed, not checked.
    [[nodiscard]] double upper(std::size_t i) const { return hi_[i]; }
    /// Width hiᵢ − loᵢ of the box along trait `i`.
    /// \pre `i < num_traits()`. Assumed, not checked.
    [[nodiscard]] double extent(std::size_t i) const { return hi_[i] - lo_[i]; }

    /// Projects a trait vector into the box, trait by trait, in place.
    ///
    /// Only the first min(g.size(), num_traits()) entries are clamped. Any further entry of
    /// `g` is left unchanged.
    ///
    /// \param g Trait vector to project.
    void clamp(std::span<double> g) const
    {
        const std::size_t n = std::min(g.size(), lo_.size());
        for (std::size_t i = 0; i < n; ++i) {
            g[i] = std::clamp(g[i], lo_[i], hi_[i]);
        }
    }

    /// Draws a trait vector uniformly from the box.
    ///
    /// Trait i is drawn from `std::uniform_real_distribution(loᵢ, hiᵢ)`, in trait order.
    ///
    /// \tparam Rng Uniform random bit generator.
    /// \param  rng Random engine.
    /// \return A vector of `num_traits()` traits.
    template <class Rng>
    [[nodiscard]] std::vector<double> sample(Rng& rng) const
    {
        std::vector<double> g(lo_.size());
        for (std::size_t i = 0; i < lo_.size(); ++i) {
            std::uniform_real_distribution<double> dist(lo_[i], hi_[i]);
            g[i] = dist(rng);
        }
        return g;
    }
};

static_assert(SearchSpace<BoxSpace>, "BoundedSearchSpace must satisfy the SearchSpace concept");

} // namespace fall_n::optim
