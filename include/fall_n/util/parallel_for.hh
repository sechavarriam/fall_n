// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `util::parallel_for`, an OpenMP loop with a static schedule that lets exceptions out.
/// An exception that leaves an OpenMP parallel region ends the program. This loop catches
/// it inside the region and raises it again on the calling thread after the loop, so the
/// caller (often a PETSc callback wrapped in `petsc::guard`) sees an ordinary C++
/// exception. Without OpenMP the loop runs in order.

#include <cstddef>
#include <exception>

namespace fall_n::util {

/// Calls `body(i)` for each i in [0, n), split among OpenMP threads when OpenMP is enabled.
///
/// With OpenMP the iterations are split with a static schedule, so the calls may run
/// concurrently and in any order. If iterations throw, the remaining iterations still run
/// and the first exception caught is raised again on the calling thread after every
/// iteration has finished. Without OpenMP the calls run in order and an exception leaves
/// the loop at once.
///
/// \tparam Body Callable invocable as `body(i)` with a `std::size_t` argument. With OpenMP
///              it must be safe to call concurrently for distinct indices.
/// \param  n    Number of iterations [-].
/// \param  body Work for one index, called as an lvalue.
/// \note An exception that `body` throws reaches the caller. With OpenMP it is the
///       first one caught.
template <class Body>
void parallel_for(std::size_t n, Body&& body)
{
#ifdef _OPENMP
    std::exception_ptr error{};
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        try {
            body(i);
        } catch (...) {
#pragma omp critical(fall_n_parallel_for_error)
            {
                if (!error)
                    error = std::current_exception();
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
#else
    for (std::size_t i = 0; i < n; ++i)
        body(i);
#endif
}

} // namespace fall_n::util
