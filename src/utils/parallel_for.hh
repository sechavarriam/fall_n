#ifndef FALL_N_UTILS_PARALLEL_FOR_HH
#define FALL_N_UTILS_PARALLEL_FOR_HH

// parallel_for: an OpenMP loop with a static schedule that lets exceptions out.
//
// An exception that leaves an OpenMP parallel region ends the program. This loop
// catches it inside the region and raises it again on the calling thread after
// the loop, so the caller (often a PETSc callback wrapped in petsc::guard) sees
// an ordinary C++ exception. Without OpenMP the loop runs in order.

#include <cstddef>
#include <exception>

namespace fall_n::util {

/// Calls `body(i)` for each i in [0, n). With OpenMP the iterations are split
/// with a static schedule. If iterations throw, the first exception caught is
/// raised again after every iteration has finished.
template <class Body>
void parallel_for(std::size_t n, Body&& body) {
#ifdef _OPENMP
    std::exception_ptr error{};
    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        try {
            body(i);
        } catch (...) {
            #pragma omp critical(fall_n_parallel_for_error)
            {
                if (!error) error = std::current_exception();
            }
        }
    }
    if (error) std::rethrow_exception(error);
#else
    for (std::size_t i = 0; i < n; ++i) body(i);
#endif
}

}  // namespace fall_n::util

#endif // FALL_N_UTILS_PARALLEL_FOR_HH
