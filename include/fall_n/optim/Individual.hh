// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once
/// \file
/// `optim::Individual`, a candidate solution with its traits and its maximized fitness.

#include <limits>
#include <vector>

namespace fall_n::optim {

/// Candidate solution of an optimizer, its behavioral traits and its maximized fitness.
///
/// "Traits" is the cultural-algorithm vocabulary [Reynolds1994_CulturalAlgorithms]. The
/// population model underneath may be evolutionary programming, a genetic algorithm, an
/// evolution strategy or another one, so the solution vector is not called a genome,
/// which is the term of one particular model.
struct Individual {
    std::vector<double> traits{}; ///< Position in the search space, one entry per trait.
    /// Objective value at `traits`, higher is fitter. −∞ until the individual is evaluated.
    double fitness = -std::numeric_limits<double>::infinity();
};

} // namespace fall_n::optim
