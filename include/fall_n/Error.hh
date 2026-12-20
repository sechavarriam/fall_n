// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `fall_n::Error`, the exception that fall_n throws, with its `fall_n::ErrorKind`, and
/// `fall_n::DomainError`, the error of kind `domain` that signals a trial state outside a
/// material's domain. A program catches `fall_n::Error` and reads `kind()` to tell an invalid
/// input from a misuse of the interface, an unsupported combination, a file that cannot be
/// read or written, or a failed PETSc call.
/// \code
/// try {
///     analysis.solve(steps);
/// } catch (const fall_n::Error& error) {
///     std::println(std::cerr, "{} error: {}", fall_n::util::to_string(error.kind()),
///                  error.what());
/// }
/// \endcode

#include <array>
#include <stdexcept>
#include <string>

#include <fall_n/util/Label.hh>

namespace fall_n {

/// What went wrong, the class of a `fall_n::Error`.
enum class ErrorKind {
    /// A value the user gave is invalid. Example: `mat::Plasticity` with E ≤ 0.
    input,
    /// A precondition or the call order of the interface is broken. Example:
    /// `Model::set_prescribed` before `Model::setup()`.
    usage,
    /// A combination that the library does not implement. Example: a binary MSH file.
    unsupported,
    /// A file cannot be opened, read or written. Example: `bc::Accelerogram::from_file` on a
    /// path that does not exist.
    io,
    /// A PETSc call failed; the exception is a `petsc::Error`. Example: `FALL_N_PETSC_CHECK`
    /// around a call that returns a nonzero code.
    petsc,
    /// A trial state outside a material's domain; the exception is a `DomainError`. Example:
    /// a Ko–Bathe return mapping that stops without an acceptable solution.
    domain,
};

/// Label table of `ErrorKind`, which `util::to_string` and `util::from_string` read.
///
/// \return One row per kind, in value order.
[[nodiscard]] constexpr std::array<util::Label<ErrorKind>, 6> labels(ErrorKind) noexcept
{
    return {{{ErrorKind::input, "input"},
             {ErrorKind::usage, "usage"},
             {ErrorKind::unsupported, "unsupported"},
             {ErrorKind::io, "io"},
             {ErrorKind::petsc, "petsc"},
             {ErrorKind::domain, "domain"}}};
}

static_assert(util::is_complete(labels(ErrorKind{})));

/// The exception that fall_n throws, with the kind of the failure.
///
/// Every exception that the library throws is a `fall_n::Error` or derives from it:
/// `petsc::Error` (kind `petsc`) for a failed PETSc call and `DomainError` (kind `domain`)
/// for a trial state outside a material's domain. `what()` starts with the qualified name of
/// the function or class that throws, for instance "fall_n::Model::fix: ...". Exceptions of
/// the standard library and of Eigen, such as std::bad_alloc or the std::out_of_range of an
/// `at()`, pass through as they are.
///
/// A solve that does not converge is not an error. The analyses return it in their report
/// (for example `NonlinearAnalysis::StepReport`, `solve::ArcReport` or `fe2::CouplingReport`)
/// and never throw it.
///
/// \note Throw `DomainError`, not an `Error` of kind `domain`: the solvers catch the
///       `DomainError` type to shorten the step.
class Error : public std::runtime_error {
public:
    /// Builds an error of a kind with its message.
    ///
    /// \param kind    Class of the failure.
    /// \param message Text that `what()` returns, starting with the qualified name of the
    ///                function or class that throws.
    Error(ErrorKind kind, const std::string& message) : std::runtime_error(message), kind_(kind) {}

    /// Builds an error of a kind with its message.
    ///
    /// \param kind    Class of the failure.
    /// \param message Text that `what()` returns. Not null.
    Error(ErrorKind kind, const char* message) : std::runtime_error(message), kind_(kind) {}

    /// Class of the failure.
    [[nodiscard]] ErrorKind kind() const noexcept { return kind_; }

private:
    ErrorKind kind_; ///< Class of the failure.
};

/// Error for a trial state outside the domain of a constitutive update, of kind `domain`.
///
/// A material update throws DomainError when it has no response for the trial state it
/// was given, for instance when its local Newton iteration stops at the iteration cap
/// without an acceptable solution. Nothing has been committed, so the global solver can
/// shorten the step and retry.
///
/// - Inside a SNES residual callback, `petsc::guard(snes, body)` reports it to SNES as a
///   function domain error, so the line search shortens the step or `SNESSolve` stops
///   with `SNES_DIVERGED_FUNCTION_DOMAIN`.
/// - Inside a SNES Jacobian callback, `petsc::guard(snes, J, P, body)` reports it as a
///   Jacobian domain error, so `SNESSolve` stops with `SNES_DIVERGED_JACOBIAN_DOMAIN`.
/// - The engines that call the assembly directly treat it as a failed step.
/// - The update of a state that the global solver has accepted (the commit) does not
///   throw it.
class DomainError : public Error {
public:
    /// Builds the error with its message.
    ///
    /// \param message Text that `what()` returns.
    explicit DomainError(const std::string& message) : Error(ErrorKind::domain, message) {}

    /// Builds the error with its message.
    ///
    /// \param message Text that `what()` returns. Not null.
    explicit DomainError(const char* message) : Error(ErrorKind::domain, message) {}
};

} // namespace fall_n
