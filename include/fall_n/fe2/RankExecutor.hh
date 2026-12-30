// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::RankExecutor, the executor of a two-scale FE² analysis that divides its sites among the
/// ranks of a communicator, and SiteOwning, the concept by which fe2::Analysis knows such an
/// executor.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <format>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include <mpi.h>

#include <fall_n/Error.hh>
#include <fall_n/fe2/Executor.hh>

namespace fall_n::fe2 {

/// An executor that gives every site to one rank of a communicator.
///
/// e.owner(site) is the rank of the site, the same answer on every rank, and e.for_each(count, fn)
/// calls fn on the sites of the calling rank only. After each pass over the sites fe2::Analysis
/// gives every rank the responses that the others computed.
///
/// \tparam E  executor type
template <class E>
concept SiteOwning = Executor<E> && requires(const E& e, std::size_t site) {
    { e.owner(site) } -> std::same_as<int>;
    { e.comm() } -> std::same_as<MPI_Comm>;
};

/// Executor that solves each local model on one rank of a communicator.
///
/// By default every rank holds the whole macro model, on PETSC_COMM_SELF, and repeats its
/// solution, while the local models are divided. A rank builds the local models of its sites and
/// gives the others to the coupled model without one:
///
/// \code
/// fe2::RankExecutor ranks{PETSC_COMM_WORLD};
/// fe2::CoupledModel<Bridge, Local> sites{bridge};
/// for (std::size_t i = 0; i < elements.size(); ++i) {
///     const fe2::Site site = bridge.find_site(elements[i]);
///     if (ranks.owns(i)) {
///         sites.add(site, make_local(site));
///     } else {
///         sites.add(site);
///     }
/// }
/// fe2::Analysis analysis{macro, std::move(sites), options, ranks};
/// \endcode
///
/// The macro model may also be divided among the ranks of the same communicator. Each site then
/// belongs to the rank that has its element: RankExecutor{comm, bridge.owners(sites)}.
///
/// Every rank makes the same calls of the analysis. The repeated macro solutions agree bit by bit
/// when the ranks run the same program on processors of the same kind, and the ranks then take the
/// same decisions; on processors that differ, use a macro model divided among the ranks.
class RankExecutor {
    MPI_Comm comm_;             ///< communicator, not owned
    int rank_{0};               ///< the calling rank [-]
    int num_ranks_{1};          ///< size of the communicator [-]
    std::vector<int> owners_{}; ///< rank of each site; empty when they alternate

public:
    /// Site i on rank i mod n, which balances sites of a like cost.
    ///
    /// \param comm  communicator, not owned; it must outlive the executor
    explicit RankExecutor(MPI_Comm comm) : comm_{comm}
    {
        MPI_Comm_rank(comm, &rank_);
        MPI_Comm_size(comm, &num_ranks_);
    }

    /// Each site on a given rank.
    ///
    /// \param comm    communicator, not owned; it must outlive the executor
    /// \param owners  rank of each site, in site order, the same list on every rank
    /// \throws fall_n::Error of kind input when an entry is not a rank of comm
    RankExecutor(MPI_Comm comm, std::vector<int> owners) : RankExecutor{comm}
    {
        for (std::size_t site = 0; site < owners.size(); ++site) {
            if (owners[site] < 0 || owners[site] >= num_ranks_) {
                throw Error{ErrorKind::input,
                            std::format("fall_n::fe2::RankExecutor: site {} is given to rank {}, "
                                        "and the communicator has {}",
                                        site, owners[site], num_ranks_)};
            }
        }
        owners_ = std::move(owners);
    }

    /// Divides sites of unequal cost: the most expensive first, each to the rank with the least
    /// work so far.
    ///
    /// \param comm   communicator, not owned; it must outlive the executor
    /// \param costs  cost of each site in any unit, such as its unknowns, in site order and the
    ///               same on every rank; equal costs alternate between the ranks
    [[nodiscard]] static RankExecutor by_cost(MPI_Comm comm, std::span<const double> costs)
    {
        RankExecutor out{comm};
        std::vector<std::size_t> order(costs.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::ranges::stable_sort(order, std::ranges::greater{},
                                 [&costs](std::size_t site) { return costs[site]; });
        std::vector<double> loads(static_cast<std::size_t>(out.num_ranks_), 0.0);
        out.owners_.assign(costs.size(), 0);
        for (const std::size_t site : order) {
            const auto least = std::ranges::min_element(loads);
            *least += costs[site];
            out.owners_[site] = static_cast<int>(least - loads.begin());
        }
        return out;
    }

    /// Communicator of the ranks.
    [[nodiscard]] MPI_Comm comm() const noexcept { return comm_; }

    /// Rank that solves a site.
    ///
    /// \param site  index of the site [-]
    /// \throws fall_n::Error of kind usage when the owners were given and there is none for it
    [[nodiscard]] int owner(std::size_t site) const
    {
        if (owners_.empty()) {
            return static_cast<int>(site % static_cast<std::size_t>(num_ranks_));
        }
        if (site >= owners_.size()) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::fe2::RankExecutor::owner: site {} of {} owners", site,
                                    owners_.size())};
        }
        return owners_[site];
    }

    /// True when the calling rank solves the site.
    ///
    /// \param site  index of the site [-]
    /// \throws fall_n::Error as owner(site)
    [[nodiscard]] bool owns(std::size_t site) const { return owner(site) == rank_; }

    /// Calls fn(i) for the sites i of the calling rank, in increasing order.
    ///
    /// \tparam Fn  callable as fn(std::size_t)
    /// \param count  number of sites of all the ranks [-]
    /// \param fn     work of one site; it must not throw, or the other ranks wait for this one
    template <typename Fn>
    void for_each(std::size_t count, Fn&& fn) const
    {
        for (std::size_t i = 0; i < count; ++i) {
            if (owns(i)) {
                fn(i);
            }
        }
    }
};

static_assert(SiteOwning<RankExecutor>);
static_assert(!SiteOwning<SerialExecutor> && !SiteOwning<OpenMPExecutor>);

} // namespace fall_n::fe2
