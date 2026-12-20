// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Executors of the per-site work of a two-scale FE² step: the concept Executor, SerialExecutor,
/// which runs the sites in index order on the calling thread, and OpenMPExecutor, which runs them
/// across an OpenMP team. Also thread_safe_local, the opt-in trait that fe2::Analysis requires before it runs
/// local models with OpenMPExecutor, and Communicators, the MPI communicators of the
/// two scales.

#include <cstddef>

#include <mpi.h>

namespace fall_n::fe2 {

/// MPI communicators of the macro scale and of the local scale of a coupled run.
///
/// Plain data. fe2::Analysis and the executors of this file do not read it: every local model
/// runs on the process that holds the macro model.
struct Communicators {
    MPI_Comm macro_comm{MPI_COMM_WORLD}; ///< communicator of the macro model
    MPI_Comm micro_comm{MPI_COMM_WORLD}; ///< communicator of the local models
    /// True when the local models run in the memory of the process of the macro model.
    bool shared_memory{true};
};

/// Opt-in trait: true when several instances of local model type L may solve concurrently.
///
/// fe2::Analysis rejects OpenMPExecutor at compile time unless the trait is true for its local
/// model type. A local model type whose step makes no call into PETSc (or into any other library
/// that is not thread safe) and whose instances share no mutable state may specialize it to true,
/// as fe2::AffineLocal does. Every local model that builds PETSc objects keeps it false: PETSc is
/// built without thread safety, and concurrent local solves race inside it (different results,
/// or a deadlock in MPI collectives).
///
/// \tparam LocalModel  local model type, without cv-qualifiers or reference
template <class LocalModel>
inline constexpr bool thread_safe_local = false;

/// An executor of the per-site work: e.for_each(count, fn) calls fn(i) once for every i in
/// [0, count). fe2::Analysis requires it of its ExecutionPolicy.
///
/// \tparam E  executor type
template <class E>
concept Executor =
    requires(const E& e, std::size_t count, void (*fn)(std::size_t)) { e.for_each(count, fn); };

/// Executor that calls fn(i) for i = 0, 1, …, count − 1 in order, on the calling thread.
///
/// It is the default executor of fe2::Analysis, and the one to use with local models that build
/// PETSc objects.
class SerialExecutor {
public:
    /// Calls fn(i) once for every i in [0, count), in increasing order.
    ///
    /// \tparam Fn  callable as fn(std::size_t)
    /// \param count  number of indices [-]
    /// \param fn     work of one index; an exception it throws propagates and skips the remaining
    ///               indices
    template <typename Fn>
    void for_each(std::size_t count, Fn&& fn) const
    {
        for (std::size_t i = 0; i < count; ++i)
            fn(i);
    }
};

/// Executor that calls fn(i) for i in [0, count) across the threads of an OpenMP team.
///
/// The indices are split in contiguous blocks (static schedule), so the order of the calls is
/// unspecified and fn must be safe to call concurrently for distinct indices. Compiled without
/// OpenMP (_OPENMP undefined) it runs the indices in order on the calling thread, as
/// SerialExecutor does. fe2::Analysis accepts it only for local models whose thread_safe_local
/// is true.
class OpenMPExecutor {
    int num_threads_{0}; ///< size of the OpenMP team; 0 or negative keeps the OpenMP default

public:
    /// \param num_threads  size of the OpenMP team [-]; 0 or a negative value keeps the default
    ///                     of the OpenMP runtime (OMP_NUM_THREADS)
    explicit OpenMPExecutor(int num_threads = 0) : num_threads_{num_threads} {}

    /// Requested size of the OpenMP team [-]; 0 or negative means the OpenMP default.
    [[nodiscard]] int num_threads() const noexcept { return num_threads_; }

    /// Calls fn(i) once for every i in [0, count), concurrently across the OpenMP team.
    ///
    /// \tparam Fn  callable as fn(std::size_t), safe to call concurrently for distinct indices
    /// \param count  number of indices [-]; converted to int, so count ≤ INT_MAX (not checked)
    /// \param fn     work of one index. With OpenMP, an exception that leaves fn inside the
    ///               parallel region terminates the program.
    template <typename Fn>
    void for_each(std::size_t count, Fn&& fn) const
    {
#ifdef _OPENMP
        if (num_threads_ > 0) {
#pragma omp parallel for schedule(static) num_threads(num_threads_)
            for (int i = 0; i < static_cast<int>(count); ++i)
                fn(static_cast<std::size_t>(i));
            return;
        }

#pragma omp parallel for schedule(static)
        for (int i = 0; i < static_cast<int>(count); ++i)
            fn(static_cast<std::size_t>(i));
#else
        for (std::size_t i = 0; i < count; ++i)
            fn(i);
#endif
    }
};

static_assert(Executor<SerialExecutor> && Executor<OpenMPExecutor>);

} // namespace fall_n::fe2
