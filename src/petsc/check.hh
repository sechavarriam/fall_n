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
//  domain) must be reported to PETSc as a domain error, not thrown. The
//  overloads guard(snes, body) for residuals and guard(snes, J, P, body)
//  for Jacobians do that for fall_n::DomainError.
// ═══════════════════════════════════════════════════════════════════════

#include <petsc.h>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

#include "../utils/DomainError.hh"

namespace fall_n::petsc::detail {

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

}  // namespace fall_n::petsc::detail

namespace fall_n::petsc {

/// Exception type for PETSc errors.  Carries the original error code.
class PetscError : public std::runtime_error {
    PetscErrorCode code_;
public:
    PetscError(PetscErrorCode code, const char* file, int line,
               const char* expr)
        : std::runtime_error(detail::format_petsc_error(code, file, line, expr)),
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

/// Keeps the exception being handled, unless one is kept already. Call it
/// only from a catch block.
inline void keep_current_exception() noexcept {
    if (!pending_error()) {
        pending_error() = std::current_exception();
    }
}

/// Assembles an operator that a callback left half filled, so PETSc never
/// meets an unassembled matrix after a domain error.
[[nodiscard]] inline PetscErrorCode assemble_operator(Mat A) noexcept {
    if (A == nullptr) return PETSC_SUCCESS;
    const PetscErrorCode begin = MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
    if (begin != PETSC_SUCCESS) return begin;
    return MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);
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
        detail::keep_current_exception();
        return PETSC_ERR_LIB;
    }
}

/// Runs the body of a SNES residual callback.
///
/// As guard(body), except for fall_n::DomainError (a trial state outside a
/// material's domain): it is reported with SNESSetFunctionDomainError and the
/// callback succeeds. SNESComputeFunction then marks the residual as not
/// finite, so the line search shortens the step, or SNESSolve stops with
/// SNES_DIVERGED_FUNCTION_DOMAIN when it cannot. Without a SNES (the residual
/// evaluated directly from C++), or when SNES refuses the report (it was told
/// to raise an error on non-convergence), the DomainError is kept like any
/// other exception and FALL_N_PETSC_CHECK raises it again.
template <class Body>
[[nodiscard]] PetscErrorCode guard(SNES snes, Body&& body) noexcept {
    try {
        std::forward<Body>(body)();
        return PETSC_SUCCESS;
    } catch (const util::DomainError&) {
        if (snes != nullptr && SNESSetFunctionDomainError(snes) == PETSC_SUCCESS) {
            return PETSC_SUCCESS;
        }
        detail::keep_current_exception();
        return PETSC_ERR_LIB;
    } catch (...) {
        detail::keep_current_exception();
        return PETSC_ERR_LIB;
    }
}

/// Runs the body of a SNES Jacobian callback.
///
/// As guard(snes, body) for residuals. A fall_n::DomainError is reported with
/// SNESSetJacobianDomainError; the check of that report is switched on for
/// this SNES (PETSc checks it by default only in debug builds), so SNESSolve
/// stops with SNES_DIVERGED_JACOBIAN_DOMAIN. In every case the operators are
/// first assembled with whatever was inserted before the error: a matrix left
/// with pending insertions would refuse the next MatZeroEntries.
template <class Body>
[[nodiscard]] PetscErrorCode guard(SNES snes, Mat jacobian, Mat preconditioner,
                                   Body&& body) noexcept {
    try {
        std::forward<Body>(body)();
        return PETSC_SUCCESS;
    } catch (const util::DomainError&) {
        const bool assembled =
            detail::assemble_operator(jacobian) == PETSC_SUCCESS
            && (preconditioner == jacobian
                || detail::assemble_operator(preconditioner) == PETSC_SUCCESS);
        if (assembled && snes != nullptr
            && SNESSetJacobianDomainError(snes) == PETSC_SUCCESS
            && SNESSetCheckJacobianDomainError(snes, PETSC_TRUE) == PETSC_SUCCESS) {
            return PETSC_SUCCESS;
        }
        detail::keep_current_exception();
        return PETSC_ERR_LIB;
    } catch (...) {
        detail::keep_current_exception();
        return PETSC_ERR_LIB;
    }
}

}  // namespace fall_n::petsc


// ── Macro ────────────────────────────────────────────────────────────
//
// An exception kept by petsc::guard is raised first, because the error
// code that reaches this point is only PETSc reporting that a callback
// failed.

#define FALL_N_PETSC_CHECK(expr)                                         \
    do {                                                                 \
        PetscErrorCode fall_n_petsc_ierr_ = (expr);                      \
        ::fall_n::petsc::rethrow_pending();                                      \
        if (fall_n_petsc_ierr_ != 0) {                                   \
            throw ::fall_n::petsc::PetscError(                                   \
                fall_n_petsc_ierr_, __FILE__, __LINE__, #expr);          \
        }                                                                \
    } while (0)


#endif // FALL_N_PETSC_CHECK_HH
