// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Error checking of PETSc calls and exception-safe PETSc callbacks.
/// `FALL_N_PETSC_CHECK` throws `petsc::Error`, a `fall_n::Error` of kind `petsc`, for a nonzero
/// PetscErrorCode in every build type. PETSc calls fall_n back from C frames (residuals,
/// Jacobians, monitors, objectives), and an exception must never unwind through those frames.
/// Each callback therefore runs its body inside `petsc::guard`, which keeps the exception for
/// the calling thread until the next `FALL_N_PETSC_CHECK` on that thread raises it again.

#include <petsc.h>
#include <exception>
#include <string>
#include <utility>

#include <fall_n/Error.hh>

namespace fall_n::petsc::detail {

/// Message of a failed PETSc call, with its location, expression, code and PETSc text.
///
/// The message reads "PETSc error in <file>:<line>", then "Expression: <expr>" and
/// "Error code: <code>" on indented lines, and "Description: <text>" when
/// `PetscErrorMessage` has a text for the code. The code that `PetscErrorMessage` returns is
/// discarded: the message is built while an error is reported, and a failed lookup only leaves
/// the description out.
///
/// \param code Error code that the call returned.
/// \param file Source file of the call, as `__FILE__` gives it. Not owned.
/// \param line Source line of the call, as `__LINE__` gives it.
/// \param expr Text of the call expression. Not owned.
/// \return The formatted message.
/// \pre `file` and `expr` are non-null, null-terminated strings. Assumed, not checked.
[[nodiscard]] inline std::string
describe(PetscErrorCode code, const char* file, int line, const char* expr)
{
    std::string msg = "PETSc error in ";
    msg += file;
    msg += ':';
    msg += std::to_string(line);
    msg += "\n  Expression: ";
    msg += expr;
    msg += "\n  Error code: ";
    msg += std::to_string(static_cast<int>(code));

    const char* text = nullptr;
    static_cast<void>(PetscErrorMessage(code, &text, nullptr));
    if (text) {
        msg += "\n  Description: ";
        msg += text;
    }
    return msg;
}

} // namespace fall_n::petsc::detail

namespace fall_n::petsc {

/// Exception for a PETSc call that returned a nonzero error code, a `fall_n::Error` of kind
/// `petsc`.
///
/// `FALL_N_PETSC_CHECK` throws it. `what()` returns the message that `detail::describe`
/// builds, with the file, line, expression, code and PETSc description of the failed call,
/// and `code()` returns the original error code.
class Error : public fall_n::Error {
    PetscErrorCode code_; ///< Error code that the failed call returned.
public:
    /// Builds the exception for a failed call.
    ///
    /// \param code Error code that the call returned.
    /// \param file Source file of the call, as `__FILE__` gives it. Not owned.
    /// \param line Source line of the call, as `__LINE__` gives it.
    /// \param expr Text of the call expression. Not owned.
    /// \pre `file` and `expr` are non-null, null-terminated strings. Assumed, not checked.
    Error(PetscErrorCode code, const char* file, int line, const char* expr)
        : fall_n::Error(ErrorKind::petsc, detail::describe(code, file, line, expr)), code_(code)
    {
    }

    /// Error code that the failed PETSc call returned.
    [[nodiscard]] PetscErrorCode code() const noexcept { return code_; }
};

namespace detail {
/// Exception caught by `guard` on this thread and not yet raised again.
///
/// The slot is a function-local thread_local rather than an inline variable. MinGW emits
/// the TLS initialization function of an inline thread_local in every object that uses
/// it, and the linker then rejects the duplicates.
///
/// \return This thread's slot. A null pointer means that no exception is pending.
inline std::exception_ptr& pending_error() noexcept
{
    thread_local std::exception_ptr error{};
    return error;
}

/// Keeps the exception being handled for this thread, unless one is kept already.
///
/// The first exception kept stays until `rethrow_pending` takes it.
///
/// \pre Called from inside a catch block. Assumed, not checked. Outside one,
///      `std::current_exception` gives a null pointer and nothing is kept.
inline void keep_current_exception() noexcept
{
    if (!pending_error()) {
        pending_error() = std::current_exception();
    }
}

/// Finishes the assembly of an operator that a callback left half filled.
///
/// After a domain error the matrix may hold pending insertions. Assembling it keeps PETSc
/// from meeting an unassembled matrix, which would refuse the next MatZeroEntries.
///
/// \param A Matrix to assemble. Not owned. A null handle is accepted and left alone.
/// \return PETSC_SUCCESS, or the first error code of MatAssemblyBegin or MatAssemblyEnd.
[[nodiscard]] inline PetscErrorCode assemble_operator(Mat A) noexcept
{
    if (A == nullptr)
        return PETSC_SUCCESS;
    const PetscErrorCode begin = MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
    if (begin != PETSC_SUCCESS)
        return begin;
    return MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);
}
} // namespace detail

/// Raises again the exception that `guard` kept on this thread, if any.
///
/// The slot is cleared before the exception is raised.
///
/// \note When an exception is pending, it is raised with its original type.
/// \post No exception is pending on this thread.
inline void rethrow_pending()
{
    if (auto error = std::exchange(detail::pending_error(), nullptr)) {
        std::rethrow_exception(error);
    }
}

/// Runs the body of a PETSc callback so that no exception unwinds through PETSc.
///
/// When `body()` returns normally the result is PETSC_SUCCESS. When it throws, the
/// exception is kept for this thread and the result is PETSC_ERR_LIB (an error in a
/// library that PETSc called), so PETSc unwinds through its own error path.
/// `rethrow_pending`, which `FALL_N_PETSC_CHECK` calls, raises it again once control is
/// back in C++, normally at the check around SNESSolve, TSSolve or TaoSolve. The first
/// exception kept wins. PETSc does not promise that its objects can be used again after
/// an error, so a kept exception ends that solve. A state that the solver can recover
/// from must be reported as a domain error instead, which the SNES overloads do.
///
/// \tparam Body Callable with no arguments. Its result is discarded.
/// \param  body Body of the callback, forwarded and called once.
/// \return PETSC_SUCCESS or PETSC_ERR_LIB.
template <class Body>
[[nodiscard]] PetscErrorCode guard(Body&& body) noexcept
{
    try {
        std::forward<Body>(body)();
        return PETSC_SUCCESS;
    } catch (...) {
        detail::keep_current_exception();
        return PETSC_ERR_LIB;
    }
}

/// Runs the body of a SNES residual callback and reports a `DomainError` to SNES.
///
/// As `guard(body)`, except for `DomainError` (a trial state outside a material's
/// domain). It is reported with `SNESSetFunctionDomainError` and the callback succeeds.
/// `SNESComputeFunction` then marks the residual as not finite, so the line search
/// shortens the step, or `SNESSolve` stops with SNES_DIVERGED_FUNCTION_DOMAIN when it
/// cannot. Without a SNES (the residual evaluated directly from C++), or when SNES refuses
/// the report (it was told to raise an error on non-convergence), the DomainError is kept
/// like any other exception and `FALL_N_PETSC_CHECK` raises it again.
///
/// \tparam Body Callable with no arguments. Its result is discarded.
/// \param  snes Solver that receives the domain error. Not owned. It may be null.
/// \param  body Body of the callback, forwarded and called once.
/// \return PETSC_SUCCESS when the body returns or the domain error was reported, and
///         PETSC_ERR_LIB otherwise.
template <class Body>
[[nodiscard]] PetscErrorCode guard(SNES snes, Body&& body) noexcept
{
    try {
        std::forward<Body>(body)();
        return PETSC_SUCCESS;
    } catch (const DomainError&) {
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

/// Runs the body of a SNES Jacobian callback and reports a `DomainError` to SNES.
///
/// As `guard(snes, body)` for residuals. A `DomainError` is reported with
/// `SNESSetJacobianDomainError`, and the check of that report is switched on for this
/// SNES (PETSc checks it by default only in debug builds), so `SNESSolve` stops with
/// SNES_DIVERGED_JACOBIAN_DOMAIN. Before the report, both operators are assembled with
/// whatever the body inserted before the error, because a matrix left with pending
/// insertions would refuse the next MatZeroEntries. When the assembly or the report
/// fails, or `snes` is null, the DomainError is kept like any other exception. Other
/// exceptions are kept without assembling the operators.
///
/// \tparam Body           Callable with no arguments. Its result is discarded.
/// \param  snes           Solver that receives the domain error. Not owned. It may be null.
/// \param  jacobian       Jacobian matrix that the body fills. Not owned. It may be null.
/// \param  preconditioner Matrix from which the preconditioner is built. Not owned. It may
///                        be null or the same handle as `jacobian`, which is then
///                        assembled once.
/// \param  body           Body of the callback, forwarded and called once.
/// \return PETSC_SUCCESS when the body returns or the domain error was reported, and
///         PETSC_ERR_LIB otherwise.
template <class Body>
[[nodiscard]] PetscErrorCode
guard(SNES snes, Mat jacobian, Mat preconditioner, Body&& body) noexcept
{
    try {
        std::forward<Body>(body)();
        return PETSC_SUCCESS;
    } catch (const DomainError&) {
        const bool assembled = detail::assemble_operator(jacobian) == PETSC_SUCCESS &&
                               (preconditioner == jacobian ||
                                detail::assemble_operator(preconditioner) == PETSC_SUCCESS);
        if (assembled && snes != nullptr && SNESSetJacobianDomainError(snes) == PETSC_SUCCESS &&
            SNESSetCheckJacobianDomainError(snes, PETSC_TRUE) == PETSC_SUCCESS) {
            return PETSC_SUCCESS;
        }
        detail::keep_current_exception();
        return PETSC_ERR_LIB;
    } catch (...) {
        detail::keep_current_exception();
        return PETSC_ERR_LIB;
    }
}

} // namespace fall_n::petsc

/// Calls a PETSc function and throws when it fails or when a callback failed inside it.
///
/// The expression is evaluated once. An exception kept by `petsc::guard` on this thread is
/// raised first, also when the call succeeded, because a nonzero code that follows a kept
/// exception is only PETSc reporting that a callback failed. Otherwise a nonzero code
/// throws `petsc::Error` with the file, line and text of the expression. The check is
/// active in every build type.
/// \code
/// FALL_N_PETSC_CHECK(VecCreate(PETSC_COMM_WORLD, &v));
/// \endcode
///
/// \param expr Expression that returns a PetscErrorCode.
/// \throws petsc::Error when `expr` returns a nonzero code and no exception is pending; its
///         kind is ErrorKind::petsc.
/// \note An exception kept by `petsc::guard` on this thread is raised with its own
///       type before the code is examined.

// clang-format off: joining the lines of the macro would remove its line splices
#define FALL_N_PETSC_CHECK(expr)                                         \
    do {                                                                 \
        PetscErrorCode fall_n_ierr_ = (expr);                      \
        ::fall_n::petsc::rethrow_pending();                                      \
        if (fall_n_ierr_ != 0) {                                   \
            throw ::fall_n::petsc::Error(                                   \
                fall_n_ierr_, __FILE__, __LINE__, #expr);          \
        }                                                                \
    } while (0)
// clang-format on
