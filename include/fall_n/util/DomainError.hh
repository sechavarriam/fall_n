#pragma once

/// \file
/// `util::DomainError`, the exception for a trial state that a constitutive update cannot
/// answer. Nothing is committed when it is thrown, so the global solver can shorten the
/// step and retry.

#include <stdexcept>

namespace fall_n::util {

/// Exception for a trial state outside the domain of a constitutive update.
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
class DomainError : public std::runtime_error {
public:
    /// Constructors of `std::runtime_error`, which take the explanatory message.
    using std::runtime_error::runtime_error;
};

}  // namespace fall_n::util
