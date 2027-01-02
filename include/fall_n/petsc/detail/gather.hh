// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The exchange of a few values among the ranks of a communicator: petsc::detail::gather_ranks for
/// a list, sum_ranks and max_ranks for the readings of a model, and run_on_ranks for a work that
/// may throw on some of them.

#include <array>
#include <cstddef>
#include <exception>
#include <format>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/Error.hh>

namespace fall_n::petsc::detail {

/// Number of ranks of a communicator [-].
[[nodiscard]] inline int num_ranks(MPI_Comm comm)
{
    int size = 1;
    MPI_Comm_size(comm, &size);
    return size;
}

/// True on rank 0 of a communicator, the one that writes the files and the messages of all.
[[nodiscard]] inline bool is_first_rank(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    return rank == 0;
}

/// Replaces each value with its sum over the ranks; nothing on one rank.
///
/// \param comm    communicator; every rank of it makes the call, with as many values
/// \param values  addends of this rank on entry, the sums on return
inline void sum_ranks(MPI_Comm comm, std::span<double> values)
{
    if (num_ranks(comm) > 1) {
        MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()), MPI_DOUBLE,
                      MPI_SUM, comm);
    }
}

/// Largest value of the ranks; the value itself on one rank.
///
/// \param comm   communicator; every rank of it makes the call
/// \param value  value of this rank
[[nodiscard]] inline double max_ranks(MPI_Comm comm, double value)
{
    if (num_ranks(comm) > 1) {
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, comm);
    }
    return value;
}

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
/// borders, such as the fields of their common nodes, and for a ranking of the elements. A field
/// of the mesh has the vectors of PETSc.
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

/// Runs a work on every rank, and makes all of them throw when it throws on one. No rank is then
/// left waiting for the others in the exchange that follows the work. On one rank it only runs the
/// work.
///
/// \param comm  communicator; every rank of it makes the call
/// \param work  callable without arguments; it communicates nothing
/// \throws the exception of its own work on a rank where it failed. On the others, a
///         fall_n::Error with the kind and the message of the first of those ranks, which is a
///         DomainError when that one is.
template <typename Work>
void run_on_ranks(MPI_Comm comm, Work&& work)
{
    if (num_ranks(comm) == 1) {
        std::forward<Work>(work)();
        return;
    }
    std::exception_ptr own{};
    ErrorKind kind = ErrorKind::usage;
    std::string message;
    try {
        std::forward<Work>(work)();
    } catch (const fall_n::Error& error) {
        own = std::current_exception();
        kind = error.kind();
        message = error.what();
    } catch (const std::exception& error) {
        own = std::current_exception();
        message = error.what();
    } catch (...) {
        own = std::current_exception();
        message = "unknown exception";
    }
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int first = own ? rank : num_ranks(comm);
    MPI_Allreduce(MPI_IN_PLACE, &first, 1, MPI_INT, MPI_MIN, comm);
    if (first == num_ranks(comm)) {
        return;
    }
    std::array<int, 2> header{static_cast<int>(kind), static_cast<int>(message.size())};
    MPI_Bcast(header.data(), 2, MPI_INT, first, comm);
    std::string text =
        rank == first ? message : std::string(static_cast<std::size_t>(header[1]), ' ');
    MPI_Bcast(text.data(), header[1], MPI_CHAR, first, comm);
    if (own) {
        std::rethrow_exception(own);
    }
    const std::string told = std::format("rank {}: {}", first, text);
    if (static_cast<ErrorKind>(header[0]) == ErrorKind::domain) {
        throw DomainError{told};
    }
    throw fall_n::Error{static_cast<ErrorKind>(header[0]), told};
}

} // namespace fall_n::petsc::detail
