// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The file from which an analysis resumes a run that ended before its end, such as after a power
/// cut: solve::RestartOptions, where and how often it is written, and solve::StateArchiving, the
/// problems whose state has a form as bytes. The checkpoints with which an analysis undoes a step
/// stay in memory and have nothing to do with it.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include <petscsys.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/type_name.hh>

namespace fall_n::solve {

/// Where and how often an analysis writes the file that it resumes from.
struct RestartOptions {
    /// Path of the file; its directory must exist. On several ranks each rank writes its own beside
    /// it, with `_r<rank>` before the extension.
    std::string path{};
    /// Accepted steps between two writes [-], 1 or more. Each write replaces the file.
    int every{1};
};

/// Checkpoint that can be written as bytes and read back.
///
/// - `unwritable_type()` names a type whose state has no form as bytes, or is empty;
/// - `write(out)` appends the bytes to a util::ByteWriter;
/// - `read(in)` replaces the values with those of a util::ByteReader. The checkpoint to read into
///   comes from the same problem, which gives its form.
///
/// \tparam C  checkpoint type
template <typename C>
concept ArchivableCheckpoint =
    requires(C& kept, const C& fixed, util::ByteWriter& out, util::ByteReader& in) {
        { fixed.unwritable_type() } -> std::convertible_to<std::string_view>;
        fixed.write(out);
        kept.read(in);
    };

/// Problem, or analysis, whose checkpoint can go to a file.
///
/// \tparam P  type with a nested checkpoint_type
template <typename P>
concept StateArchiving = ArchivableCheckpoint<typename std::remove_cvref_t<P>::checkpoint_type>;

namespace detail {

/// Name of a type without a form as bytes in a checkpoint of any type; empty when there is none.
template <typename C>
[[nodiscard]] std::string_view unwritable_type_of(const C& kept)
{
    if constexpr (ArchivableCheckpoint<C>) {
        return kept.unwritable_type();
    } else {
        return util::type_name<C>();
    }
}

/// Throws the error of a state without a form as bytes.
///
/// \param name  type of the state, or a description of it
/// \throws fall_n::Error of kind usage, always
[[noreturn]] inline void refuse_bytes(std::string_view name)
{
    throw Error{ErrorKind::usage,
                std::format("fall_n::solve: the state of {} has no form as bytes, so it cannot go "
                            "to a restart file. List its fields in a member each_variable.",
                            name)};
}

/// Appends the bytes of a checkpoint of any type.
///
/// \throws fall_n::Error of kind usage when it has no form as bytes
template <typename C>
void write_kept([[maybe_unused]] util::ByteWriter& out, const C& kept)
{
    if constexpr (ArchivableCheckpoint<C>) {
        kept.write(out);
    } else {
        refuse_bytes(unwritable_type_of(kept));
    }
}

/// Replaces a checkpoint of any type with that of the bytes.
///
/// \throws fall_n::Error of kind usage when it has no form as bytes
template <typename C>
void read_kept([[maybe_unused]] util::ByteReader& in, C& kept)
{
    if constexpr (ArchivableCheckpoint<C>) {
        kept.read(in);
    } else {
        refuse_bytes(unwritable_type_of(kept));
    }
}

/// First bytes of a restart file.
struct RestartHeader {
    std::uint64_t magic{0x46'4E'52'53'54'41'52'54ull}; ///< "FNRSTART", and the byte order with it
    std::uint32_t version{1};                          ///< layout of the file
    std::uint16_t index_size{sizeof(PetscInt)};        ///< size of an index of PETSc [B]
    std::uint16_t scalar_size{sizeof(PetscScalar)};    ///< size of a number of PETSc [B]
    std::int32_t num_ranks{1};                         ///< ranks of the run
    std::int32_t rank{0};                              ///< rank that wrote the file
    std::int64_t step{0};                              ///< accepted steps of the state
    std::uint64_t kind{0};                             ///< hash of the name of the analysis
    std::uint64_t num_bytes{0};                        ///< length of the state [B]
    std::uint64_t checksum{0};                         ///< hash of the bytes of the state
};

/// 64-bit FNV-1a hash of bytes.
[[nodiscard]] inline std::uint64_t hash_of(std::span<const std::byte> bytes) noexcept
{
    std::uint64_t h = 0xCBF29CE484222325ull;
    for (const std::byte b : bytes) {
        h = (h ^ std::to_integer<std::uint64_t>(b)) * 0x00000100000001B3ull;
    }
    return h;
}

/// Hash of the name of an analysis.
[[nodiscard]] inline std::uint64_t hash_of(std::string_view name) noexcept
{
    return hash_of(std::as_bytes(std::span{name}));
}

/// Path of the file of one rank.
[[nodiscard]] inline std::filesystem::path restart_path(const std::string& path, MPI_Comm comm)
{
    const std::filesystem::path whole{path};
    if (petsc::detail::num_ranks(comm) == 1) {
        return whole;
    }
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    return whole.parent_path() /
           std::format("{}_r{}{}", whole.stem().string(), rank, whole.extension().string());
}

/// Writes bytes to a file and waits until they are on the disk.
/// \throws fall_n::Error of kind io when the file cannot be opened or written
inline void write_through(const std::filesystem::path& path,
                          std::span<const std::byte> head,
                          std::span<const std::byte> body)
{
    std::FILE* const file = std::fopen(path.string().c_str(), "wb");
    bool written = file != nullptr;
    if (written) {
        written = std::fwrite(head.data(), 1, head.size(), file) == head.size() &&
                  std::fwrite(body.data(), 1, body.size(), file) == body.size() &&
                  std::fflush(file) == 0;
#if defined(_WIN32)
        written = written && _commit(_fileno(file)) == 0;
#else
        written = written && fsync(fileno(file)) == 0;
#endif
        written = std::fclose(file) == 0 && written;
    }
    if (!written) {
        throw Error{
            ErrorKind::io,
            std::format("fall_n::solve: the restart file {} cannot be written", path.string())};
    }
}

/// Writes the state of an analysis on every rank, first beside the file and then in its place, so
/// that a cut leaves the file of the write before.
///
/// \param path   RestartOptions::path
/// \param comm   communicator of the problem; every rank of it makes the call
/// \param kind   name of the analysis
/// \param step   accepted steps of the state [-]
/// \param state  bytes of the state of this rank
/// \throws fall_n::Error of kind io, on every rank, when one of them cannot write
inline void write_restart(const std::string& path,
                          MPI_Comm comm,
                          std::string_view kind,
                          std::int64_t step,
                          std::span<const std::byte> state)
{
    const std::filesystem::path target = restart_path(path, comm);
    std::filesystem::path beside = target;
    beside += ".part";
    petsc::detail::run_on_ranks(comm, [&] {
        RestartHeader header{.step = step,
                             .kind = hash_of(kind),
                             .num_bytes = std::uint64_t{state.size()},
                             .checksum = hash_of(state)};
        MPI_Comm_size(comm, &header.num_ranks);
        MPI_Comm_rank(comm, &header.rank);
        util::ByteWriter head;
        head.write(header);
        write_through(beside, head.bytes(), state);
    });
    petsc::detail::run_on_ranks(comm, [&] {
        std::error_code error;
        std::filesystem::rename(beside, target, error);
        if (error) {
            throw Error{ErrorKind::io,
                        std::format("fall_n::solve: the restart file {} cannot be replaced: {}",
                                    target.string(), error.message())};
        }
    });
}

/// Reads the bytes that write_restart wrote on this rank.
///
/// \param path  RestartOptions::path of the run that wrote them
/// \param comm  communicator of the problem; every rank of it makes the call
/// \param kind  name of the analysis that reads
/// \return the bytes of the state
/// \throws fall_n::Error of kind io, on every rank, when a file is missing, was cut or changed, is
///         of another analysis, of another number of ranks or of a machine with other sizes, or
///         when the files of the ranks are of different steps
[[nodiscard]] inline std::vector<std::byte>
read_restart(const std::string& path, MPI_Comm comm, std::string_view kind)
{
    const std::filesystem::path source = restart_path(path, comm);
    std::vector<std::byte> state;
    RestartHeader header{};
    petsc::detail::run_on_ranks(comm, [&] {
        const auto fail = [&source](std::string_view reason) {
            throw Error{ErrorKind::io, std::format("fall_n::solve: the restart file {} {}",
                                                   source.string(), reason)};
        };
        std::error_code error;
        const auto size = std::filesystem::file_size(source, error);
        std::FILE* const file = error ? nullptr : std::fopen(source.string().c_str(), "rb");
        if (file == nullptr) {
            fail("cannot be opened");
        }
        std::vector<std::byte> bytes(static_cast<std::size_t>(size));
        const std::size_t num_read = std::fread(bytes.data(), 1, bytes.size(), file);
        std::fclose(file);
        if (num_read != bytes.size() || bytes.size() < sizeof(RestartHeader)) {
            fail("ends before its state");
        }
        util::ByteReader in{bytes};
        in.read(header);
        constexpr RestartHeader expected{};
        if (header.magic != expected.magic || header.version != expected.version ||
            header.index_size != expected.index_size ||
            header.scalar_size != expected.scalar_size) {
            fail("is not one of this version of fall_n on this kind of machine");
        }
        int num_ranks = 1;
        int rank = 0;
        MPI_Comm_size(comm, &num_ranks);
        MPI_Comm_rank(comm, &rank);
        if (header.num_ranks != num_ranks || header.rank != rank) {
            fail(std::format("is of rank {} of {}, and this is rank {} of {}", header.rank,
                             header.num_ranks, rank, num_ranks));
        }
        if (header.kind != hash_of(kind)) {
            fail(std::format("is not of a {}", kind));
        }
        state.assign(bytes.begin() + sizeof(RestartHeader), bytes.end());
        if (header.num_bytes != std::uint64_t{state.size()} || header.checksum != hash_of(state)) {
            fail("was cut or changed");
        }
    });
    const auto steps = petsc::detail::gather_ranks<std::int64_t>(comm, std::span{&header.step, 1});
    if (std::ranges::adjacent_find(steps.values, std::ranges::not_equal_to{}) !=
        steps.values.end()) {
        throw Error{ErrorKind::io,
                    std::format("fall_n::solve: the restart files of {} are of different steps on "
                                "different ranks",
                                path)};
    }
    return state;
}

/// Writes the restart file of an analysis at its accepted steps.
class RestartWriter {
    std::optional<RestartOptions> options_{}; ///< the file; empty for none

public:
    /// Sets the file and the steps between two writes.
    ///
    /// \param options     path and steps between two writes
    /// \param comm        communicator of the problem; every rank of it makes the call
    /// \param unwritable  type of the state of this rank without a form as bytes; empty for none
    /// \throws fall_n::Error of kind usage, on every rank, when the path is empty, when `every` is
    ///         less than 1, or when `unwritable` is not empty on one of them
    void set(RestartOptions options, MPI_Comm comm, std::string_view unwritable)
    {
        petsc::detail::run_on_ranks(comm, [&] {
            if (options.path.empty() || options.every < 1) {
                throw Error{ErrorKind::usage,
                            "fall_n::solve::RestartOptions: give a path, and 1 or more steps "
                            "between two writes"};
            }
            if (!unwritable.empty()) {
                refuse_bytes(unwritable);
            }
        });
        options_ = std::move(options);
    }

    /// Writes the state after an accepted step, when the step is one of those to write.
    ///
    /// \param comm  communicator of the problem; every rank of it makes the call
    /// \param kind  name of the analysis
    /// \param step  number of the step [-]
    /// \param fill  callable that appends the bytes of the state of this rank to a
    ///              util::ByteWriter
    /// \throws fall_n::Error of kind io when the file cannot be written, and what fill throws
    template <std::invocable<util::ByteWriter&> Fill>
    void write(MPI_Comm comm, std::string_view kind, std::int64_t step, Fill&& fill) const
    {
        if (!options_ || step % options_->every != 0) {
            return;
        }
        util::ByteWriter state;
        petsc::detail::run_on_ranks(comm, [&] { fill(state); });
        write_restart(options_->path, comm, kind, step, state.bytes());
    }

    /// The same with the checkpoint of an analysis.
    ///
    /// \param analysis  analysis that accepted the step, a StateArchiving
    /// \param comm      communicator of its problem
    /// \param kind      name of the analysis
    /// \param step      number of the step [-]
    /// \throws fall_n::Error of kind io when the file cannot be written
    template <StateArchiving Analysis>
    void
    write(const Analysis& analysis, MPI_Comm comm, std::string_view kind, std::int64_t step) const
    {
        write(comm, kind, step,
              [&analysis](util::ByteWriter& state) { analysis.checkpoint().write(state); });
    }
};

/// Hands the state of a restart file to a callable, which must read all of it.
///
/// \param path  RestartOptions::path of the run that wrote the file
/// \param comm  communicator of the problem; every rank of it makes the call
/// \param kind  name of the analysis that reads
/// \param take  callable that reads the state from a util::ByteReader
/// \throws fall_n::Error of kind io, on every rank, when the file is not one of this analysis or of
///         this model, and what take throws
template <std::invocable<util::ByteReader&> Take>
void take_restart(const std::string& path, MPI_Comm comm, std::string_view kind, Take&& take)
{
    const std::vector<std::byte> bytes = read_restart(path, comm, kind);
    petsc::detail::run_on_ranks(comm, [&] {
        util::ByteReader in{bytes};
        take(in);
        if (in.remaining() != 0) {
            throw Error{
                ErrorKind::io,
                std::format("fall_n::solve: the restart file {} is of another model", path)};
        }
    });
}

/// Puts an analysis at the state of a restart file.
///
/// \param analysis  analysis of the same program, set up
/// \param comm      communicator of its problem
/// \param kind      name of the analysis
/// \param path      RestartOptions::path of the run that wrote the file
/// \return the checkpoint that was restored
/// \throws fall_n::Error of kind io when the file is not one of this analysis, and of kind usage
///         when a type of the state has no form as bytes
template <StateArchiving Analysis>
typename Analysis::checkpoint_type
restore_run(Analysis& analysis, MPI_Comm comm, std::string_view kind, const std::string& path)
{
    auto kept = std::as_const(analysis).checkpoint();
    take_restart(path, comm, kind, [&kept](util::ByteReader& in) { kept.read(in); });
    analysis.restore(kept);
    return kept;
}

} // namespace detail

} // namespace fall_n::solve
