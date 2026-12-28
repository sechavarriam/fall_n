// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// bc::LoadCombination, a list of load cases of a model with the coefficient of each, such as
/// 1.2 D + 1.6 L. A control law and a linear analysis apply one to a model.

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace fall_n::bc {

/// A combination of load cases: each case of the list with its coefficient γ.
///
/// A model keeps one vector of loads per load case (Model::load_case) and one load factor per
/// case, so that its external force is Σ λ_c f_c. A combination names some of those cases and
/// gives each a coefficient. Applied at a level p (Model::set_load_factors), it sets the load
/// factor of each of its cases to p γ and leaves the cases that it does not name as they are. A
/// control law moves the cases of its combination that way along a static path
/// (solve::LoadControl), and LinearAnalysis solves one at p = 1.
///
/// \code
/// fall_n::bc::LoadCombination strength{{"dead", 1.2}, {"live", 1.6}};
/// \endcode
///
/// The empty name is the default case of a model, the one of the loads added without a case. A
/// combination without cases is empty, which a control law reads as every case of the model.
struct LoadCombination {
    /// The cases of the combination, each with its coefficient γ [-], in the order given.
    std::vector<std::pair<std::string, double>> factors{};

    /// A combination without cases.
    LoadCombination() = default;

    /// A combination from a list of cases with their coefficients.
    ///
    /// \param list  pairs of the name of a load case and its coefficient γ [-]
    LoadCombination(std::initializer_list<std::pair<std::string, double>> list) : factors{list} {}

    /// True when the combination names no case.
    [[nodiscard]] bool empty() const noexcept { return factors.empty(); }
};

} // namespace fall_n::bc
