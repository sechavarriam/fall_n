// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Strain-driven sampling of a material instance along a prescribed strain path. sample_curve
/// evaluates the stress at each strain, records a CurveSample (two scalar projections and the
/// step index) and commits the strain before moving to the next one. The path is a plain range
/// of strains and no global solver takes part. A force-controlled path would need an inverse
/// local solve and is outside this header.

#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <fall_n/mat/ConjugatePair.hh>

namespace fall_n::mat {

/// One point of a sampled curve.
struct CurveSample {
    /// Projection of the strain, as the abscissa projector returns it.
    double abscissa{0.0};
    /// Projection of the stress, as the ordinate projector returns it.
    double ordinate{0.0};
    /// Step index as a double [-].
    double path_parameter{0.0};
    /// Index of the strain in the path, from 0.
    std::size_t step{0};
};

namespace detail {

/// A site that advances its history through commit(k).
template <typename MaterialType, typename StrainType>
concept StrainCommitting = requires(MaterialType& site, const StrainType& k) { site.commit(k); };

} // namespace detail

/// Commits strain k on site through site.commit(k).
///
/// \tparam MaterialType  instance with commit(k) (checked at compile time)
/// \tparam StrainType  strain type of the site
/// \param site  instance whose internal variables and stored strain advance
/// \param k  strain to commit
template <typename MaterialType, typename StrainType>
inline void commit_protocol_step(MaterialType& site, const StrainType& k)
{
    if constexpr (detail::StrainCommitting<MaterialType, StrainType>) {
        site.commit(k);
    } else {
        static_assert(std::is_void_v<MaterialType>,
                      "commit_protocol_step requires a site with commit(k).");
    }
}

/// Drives site along history and returns one sample per strain.
///
/// For each strain k in order it computes σ = site.stress(k) with the internal variables
/// committed so far, records (abscissa_of(k), ordinate_of(σ), step) and then commits k. The
/// stress at a step therefore sees the history of the previous steps only.
///
/// \tparam MaterialType  instance with stress(k) and commit(k)
/// \tparam HistoryRange  range of strains usable with std::begin and std::end
/// \tparam AbscissaProjector  callable from a strain to a number
/// \tparam OrdinateProjector  callable from a stress to a number
/// \param site  instance to drive. Its state advances by one commit per strain
/// \param history  strain path
/// \param abscissa_of  projection of each strain onto the abscissa
/// \param ordinate_of  projection of each stress onto the ordinate
/// \return  the samples in path order
/// \post  site holds the last strain of history as committed
template <typename MaterialType,
          typename HistoryRange,
          typename AbscissaProjector,
          typename OrdinateProjector>
    requires requires(const HistoryRange& history) {
        std::begin(history);
        std::end(history);
    }
inline std::vector<CurveSample> sample_curve(MaterialType& site,
                                             const HistoryRange& history,
                                             AbscissaProjector&& abscissa_of,
                                             OrdinateProjector&& ordinate_of)
{
    std::vector<CurveSample> out;

    std::size_t step = 0;
    for (const auto& k : history) {
        const auto response = site.stress(k);
        out.push_back(CurveSample{
            .abscissa = static_cast<double>(std::invoke(abscissa_of, k)),
            .ordinate = static_cast<double>(std::invoke(ordinate_of, response)),
            .path_parameter = static_cast<double>(step),
            .step = step,
        });
        commit_protocol_step(site, k);
        ++step;
    }

    return out;
}

} // namespace fall_n::mat
