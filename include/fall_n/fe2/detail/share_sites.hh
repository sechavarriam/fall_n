// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The exchange of the per-site results of a two-scale analysis among the ranks that computed them
/// (fe2::SiteOwning).

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include <mpi.h>

#include <fall_n/fe2/RankExecutor.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/util/bytes.hh>

namespace fall_n::fe2::detail {

/// Gives every rank the values of the sites of the others. Nothing with an executor that runs all
/// the sites on the calling rank.
///
/// \param executor  executor of the sites; every rank of a SiteOwning one makes the call
/// \param values    one value per site; those of the sites of this rank are read and the others
///                  are written
/// \throws fall_n::Error of kind usage when the executor has no owner for a site
template <Executor ExecutionPolicy, mat::Archivable T>
void share_sites([[maybe_unused]] const ExecutionPolicy& executor,
                 [[maybe_unused]] std::span<T> values)
{
    if constexpr (SiteOwning<ExecutionPolicy>) {
        const MPI_Comm comm = executor.comm();
        if (petsc::detail::num_ranks(comm) == 1) {
            return;
        }
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        util::ByteWriter out;
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (executor.owner(i) == rank) {
                mat::detail::write_value(out, values[i]);
            }
        }
        const auto lists = petsc::detail::gather_ranks(comm, out.bytes());
        std::vector<util::ByteReader> readers;
        for (int r = 0; r < lists.num_ranks(); ++r) {
            readers.emplace_back(lists.of(r));
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            const int owner = executor.owner(i);
            if (owner != rank) {
                mat::detail::read_value(readers[static_cast<std::size_t>(owner)], values[i]);
            }
        }
    }
}

/// The same for one text per site.
///
/// \param executor  executor of the sites; every rank of a SiteOwning one makes the call
/// \param texts     one text per site
template <Executor ExecutionPolicy>
void share_sites([[maybe_unused]] const ExecutionPolicy& executor,
                 [[maybe_unused]] std::span<std::string> texts)
{
    if constexpr (SiteOwning<ExecutionPolicy>) {
        std::vector<std::size_t> lengths(texts.size());
        for (std::size_t i = 0; i < texts.size(); ++i) {
            lengths[i] = texts[i].size();
        }
        share_sites(executor, std::span{lengths});
        const MPI_Comm comm = executor.comm();
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        std::string own;
        for (std::size_t i = 0; i < texts.size(); ++i) {
            if (executor.owner(i) == rank) {
                own += texts[i];
            }
        }
        const auto lists = petsc::detail::gather_ranks(comm, std::span<const char>{own});
        std::vector<std::size_t> starts(lists.offsets.begin(), lists.offsets.end() - 1);
        for (std::size_t i = 0; i < texts.size(); ++i) {
            const int owner = executor.owner(i);
            std::size_t& start = starts[static_cast<std::size_t>(owner)];
            if (owner != rank) {
                texts[i].assign(lists.values.data() + start, lengths[i]);
            }
            start += lengths[i];
        }
    }
}

} // namespace fall_n::fe2::detail
