// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once
/// \file
/// Concepts of the optimization layer, `optim::Objective` and `optim::SearchSpace`.
/// Objectives are always maximized. A higher value means a fitter individual, and a
/// minimization problem negates its cost inside the objective, as the tests do. The layer
/// depends on the standard library only (no PETSc, Eigen or finite element types). A trait
/// vector is a contiguous block of doubles viewed through `std::span`, stored in the
/// caller's `std::vector<double>`.

#include <concepts>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

namespace fall_n::optim {

/// Callable that maps a trait vector to the scalar fitness that the optimizers maximize.
///
/// A type models the concept when a mutable object of it can be called with a
/// `std::span<const double>` and returns a value convertible to `double`. The optimizers
/// call it once per evaluated candidate, with traits already clamped into the search
/// space. The concept keeps the optimizers free of any dependency on what the objective
/// computes, for instance a finite element analysis that the callable closes over.
///
/// \tparam F Type to test.
template <class F>
concept Objective = requires(F f, std::span<const double> genome) {
    { f(genome) } -> std::convertible_to<double>;
};

/// Bounded box of real traits that an optimizer can sample and project candidates onto.
///
/// A type models the concept when a const object `s`, an index `i`, a span of traits `g`
/// and a `std::mt19937_64` engine `rng` support these calls.
/// - `s.num_traits()` gives the number of traits, convertible to `std::size_t`.
/// - `s.lower(i)` and `s.upper(i)` give the bounds of trait i, convertible to `double`.
/// - `s.clamp(g)` returns void and projects `g` into the box in place.
/// - `s.sample(rng)` gives an admissible trait vector drawn uniformly, convertible to
///   `std::vector<double>`.
///
/// The optimizers use the bounds to scale their steps, `clamp` to repair candidates that
/// leave the box and `sample` to draw the initial population. The concept checks `sample`
/// with `std::mt19937_64`, the default engine of the optimizers.
///
/// \tparam S Type to test.
template <class S>
concept SearchSpace = requires(const S s, std::size_t i, std::span<double> g, std::mt19937_64 rng) {
    { s.num_traits() } -> std::convertible_to<std::size_t>;
    { s.lower(i) } -> std::convertible_to<double>;
    { s.upper(i) } -> std::convertible_to<double>;
    { s.clamp(g) } -> std::same_as<void>;
    { s.sample(rng) } -> std::convertible_to<std::vector<double>>;
};

} // namespace fall_n::optim
