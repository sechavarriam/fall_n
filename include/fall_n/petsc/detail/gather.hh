// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// petsc::detail::gather_ranks, the exchange of a short list among the ranks of a communicator.

#include <cstddef>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/Error.hh>

namespace fall_n::petsc::detail {

/// The values that each rank of a communicator gave to gather_ranks.
///
/// \tparam T  type of the values
template <typename T>
struct RankLists {
    std::vector<T> values;            ///< the values of rank 0, then those of rank 1, and so on
    std::vector<std::size_t> offsets; ///< start of each rank in values, and their number

    /// Number of ranks [-].
    [[nodiscard]] int num_ranks() const noexcept { return static_cast<int>(offsets.size()) - 1; }

    /// The values that one rank gave.
    ///
    /// \pre 0 ≤ rank < num_ranks() (not checked)
    [[nodiscard]] std::span<const T> of(int rank) const noexcept
    {
        const auto r = static_cast<std::size_t>(rank);
        return std::span{values}.subspan(offsets[r], offsets[r + 1] - offsets[r]);
    }
};

/// Gives every rank the lists of all of them (MPI_Allgatherv).
///
/// Every rank holds the whole result, so it is meant for what the ranks share along their
/// borders, such as the fields of their common nodes, and not for a field of the mesh.
///
/// \tparam T    trivially copyable type
/// \param comm  communicator; every rank of it makes the call
/// \param own   values of this rank, of any length
/// \return the values by rank, the same on every rank
/// \throws fall_n::Error of kind unsupported when the values do not fit in the counts of MPI
template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] RankLists<T> gather_ranks(MPI_Comm comm, std::span<const T> own)
{
    int num_ranks = 1;
    MPI_Comm_size(comm, &num_ranks);
    const auto size = static_cast<std::size_t>(num_ranks);

    const long long count = static_cast<long long>(own.size());
    std::vector<long long> counts(size);
    MPI_Allgather(&count, 1, MPI_LONG_LONG, counts.data(), 1, MPI_LONG_LONG, comm);

    RankLists<T> out;
    out.offsets.assign(size + 1, 0);
    for (std::size_t r = 0; r < size; ++r) {
        out.offsets[r + 1] = out.offsets[r] + static_cast<std::size_t>(counts[r]);
    }
    if (!std::in_range<int>(out.offsets.back())) {
        throw fall_n::Error{
            ErrorKind::unsupported,
            "fall_n::petsc::detail::gather_ranks: the ranks share more values than the "
            "counts of MPI hold"};
    }

    const std::vector<int> lengths(counts.begin(), counts.end());
    const std::vector<int> starts(out.offsets.begin(), out.offsets.end() - 1);
    out.values.resize(out.offsets.back());
    MPI_Datatype type = MPI_DATATYPE_NULL;
    MPI_Type_contiguous(static_cast<int>(sizeof(T)), MPI_BYTE, &type);
    MPI_Type_commit(&type);
    MPI_Allgatherv(own.data(), static_cast<int>(own.size()), type, out.values.data(),
                   lengths.data(), starts.data(), type, comm);
    MPI_Type_free(&type);
    return out;
}

} // namespace fall_n::petsc::detail
