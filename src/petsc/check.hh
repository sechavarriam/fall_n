#ifndef FALL_N_PETSC_CHECK_HH
#define FALL_N_PETSC_CHECK_HH

// ═══════════════════════════════════════════════════════════════════════
//  PETSc error checking for fall_n.
//
//  Usage:
//      FALL_N_PETSC_CHECK(VecCreate(PETSC_COMM_WORLD, &v));
//
//  A nonzero PetscErrorCode throws petsc::PetscError with file, line and
//  code. The check is active in every build type.
//
//  Callbacks. PETSc calls fall_n back from C frames (residuals, Jacobians,
//  monitors, objectives). An exception must never unwind through those
//  frames. Each callback therefore runs its body inside petsc::guard, which
//  catches the exception, keeps it for the calling thread and returns an
//  error code, so PETSc unwinds through its own error path. The next
//  FALL_N_PETSC_CHECK on that thread, normally the one around SNESSolve,
//  TSSolve or TaoSolve, raises the original exception again.
//
//  PETSc does not promise that its objects can be used again after an
//  error. An exception kept by the guard therefore ends that solver. A
//  state a callback can recover from (a trial point outside a material's
//  domain) must be reported to PETSc as a domain error, not thrown.
// ═══════════════════════════════════════════════════════════════════════

#include <petsc.h>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace petsc {

/// Format a PETSc error into a human-readable message.
[[nodiscard]] inline std::string
format_petsc_error(PetscErrorCode code, const char* file, int line,
                   const char* expr) {
    std::string msg = "PETSc error in ";
    msg += file;
    msg += ':';
    msg += std::to_string(line);
    msg += "\n  Expression: ";
    msg += expr;
    msg += "\n  Error code: ";
    msg += std::to_string(static_cast<int>(code));

    const char* text = nullptr;
    PetscErrorMessage(code, &text, nullptr);
    if (text) {
        msg += "\n  Description: ";
        msg += text;
    }
    return msg;
}

/// Exception type for PETSc errors.  Carries the original error code.
class PetscError : public std::runtime_error {
    PetscErrorCode code_;
public:
    PetscError(PetscErrorCode code, const char* file, int line,
               const char* expr)
        : std::runtime_error(format_petsc_error(code, file, line, expr)),
          code_(code) {}

    [[nodiscard]] PetscErrorCode code() const noexcept { return code_; }
};

namespace detail {
/// Exception caught by guard() on this thread and not yet raised again.
///
/// A function-local thread_local rather than an inline variable: MinGW emits
/// the TLS initialization function of an inline thread_local in every object
/// that uses it, and the linker then rejects the duplicates.
inline std::exception_ptr& pending_error() noexcept {
    thread_local std::exception_ptr error{};
    return error;
}
} // namespace detail

/// Raises again the exception that guard() kept on this thread, if any.
inline void rethrow_pending() {
    if (auto error = std::exchange(detail::pending_error(), nullptr)) {
        std::rethrow_exception(error);
    }
}

/// Runs the body of a PETSc callback.
///
/// Returns PETSC_SUCCESS when `body()` returns normally. When it throws, the
/// exception is kept for this thread and the callback returns PETSC_ERR_LIB
/// (an error in a library that PETSc called), so PETSc unwinds through its
/// own error path. rethrow_pending(), which FALL_N_PETSC_CHECK calls, raises
/// it again once control is back in C++. The first exception kept wins.
template <class Body>
[[nodiscard]] PetscErrorCode guard(Body&& body) noexcept {
    try {
        std::forward<Body>(body)();
        return PETSC_SUCCESS;
    } catch (...) {
        if (!detail::pending_error()) {
            detail::pending_error() = std::current_exception();
        }
        return PETSC_ERR_LIB;
    }
}

} // namespace petsc


// ── Macro ────────────────────────────────────────────────────────────
//
// An exception kept by petsc::guard is raised first, because the error
// code that reaches this point is only PETSc reporting that a callback
// failed.

#define FALL_N_PETSC_CHECK(expr)                                         \
    do {                                                                 \
        PetscErrorCode fall_n_petsc_ierr_ = (expr);                      \
        ::petsc::rethrow_pending();                                      \
        if (fall_n_petsc_ierr_ != 0) {                                   \
            throw ::petsc::PetscError(                                   \
                fall_n_petsc_ierr_, __FILE__, __LINE__, #expr);          \
        }                                                                \
    } while (0)


#endif // FALL_N_PETSC_CHECK_HH
