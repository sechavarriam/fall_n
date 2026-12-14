#ifndef FALL_N_UTILS_DOMAIN_ERROR_HH
#define FALL_N_UTILS_DOMAIN_ERROR_HH

// ═══════════════════════════════════════════════════════════════════════
//  fall_n::DomainError — a trial state a constitutive update cannot answer.
//
//  A material update throws DomainError when it has no response for the
//  trial state it was given, for instance when its local Newton iteration
//  stops at the iteration cap without an acceptable solution. Nothing has
//  been committed, so the global solver can shorten the step and retry:
//
//    - inside a SNES residual or Jacobian callback, petsc::guard(snes, ...)
//      reports it to SNES as a domain error, so the line search shortens
//      the step or SNESSolve returns SNES_DIVERGED_FUNCTION_DOMAIN;
//    - the engines that call the assembly directly treat it as a failed
//      step;
//    - the update of a state the global solver has accepted (commit) does
//      not throw it.
// ═══════════════════════════════════════════════════════════════════════

#include <stdexcept>

namespace fall_n::util {

class DomainError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

}  // namespace fall_n::util

#endif // FALL_N_UTILS_DOMAIN_ERROR_HH
