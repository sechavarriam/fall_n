// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::StrainLimit, the failure criterion of a uniaxial point that measures its strain against a
/// limit in tension and another in compression, such as the yield strain of a bar or the cracking
/// and peak strains of the concrete of a fiber.

#include <limits>
#include <string_view>

#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/spaces.hh>

namespace fall_n::mat {

/// Strain demand of a uniaxial point: ε/ε_t in tension and |ε|/ε_c in compression.
///
/// The demand is 1 when the accepted strain reaches the limit of its sign. The criterion has no
/// memory: its demand is the one of the last accepted strain. mat::Envelope keeps the largest.
/// A limit left at its default, infinity, gives no demand on its side.
///
/// \code
/// // The bars against their yield strain, the cover against cracking and its strain at peak.
/// const auto bars = steel.with(mat::StrainLimit{.tension = 2.1e-3, .compression = 2.1e-3});
/// const auto cover = concrete.with(mat::StrainLimit{.tension = 1.0e-4, .compression = 2.0e-3});
/// \endcode
struct StrainLimit {
    /// Constitutive space of the points it follows.
    using space_type = Uniaxial;

    /// Limit strain in tension ε_t > 0 [-] (not checked); no limit by default.
    double tension{std::numeric_limits<double>::infinity()};
    /// Limit strain in compression ε_c > 0, as a magnitude [-] (not checked); no limit by default.
    double compression{std::numeric_limits<double>::infinity()};
    /// Name of the limit, which the demand of a point and of an element carries along, such as
    /// "reinforcing_steel_yield". Empty by default. The text must outlive the points of the
    /// material, as a string literal does.
    std::string_view name{};

    /// Demand of an accepted increment. See mat::PointCriterion.
    ///
    /// \param in   the accepted strain ε
    /// \param out  the demand: ε/ε_t for ε ≥ 0 and −ε/ε_c otherwise
    void advance(const CriterionInput<StrainLimit>& in, CriterionOutput<StrainLimit>& out) const
    {
        const double strain = in.strain[0];
        out.demand = strain >= 0.0 ? strain / tension : -strain / compression;
    }
};

} // namespace fall_n::mat
