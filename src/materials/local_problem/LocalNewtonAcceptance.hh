#ifndef FALL_N_LOCAL_NEWTON_ACCEPTANCE_HH
#define FALL_N_LOCAL_NEWTON_ACCEPTANCE_HH

// =============================================================================
//  LocalNewtonAcceptance.hh
// =============================================================================
//
//  When a local Newton iteration may stop, and how it reports that it may not.
//
//  A local Newton iteration converges when its residual drops below the
//  solver tolerance. An iteration that reaches its cap first is accepted only
//  when the Newton correction at the returned iterate is at most
//  local_newton_step_tolerance times the size of the unknown: the iterate is
//  then known to about eight significant digits and the residual left over is
//  the round-off of its evaluation (a stress residual in Pa cannot drop below
//  an absolute 1e-12). Any other iterate at the cap is reported: the trial
//  update throws fall_n::DomainError and the global solver shortens the step.
//
//  The tolerance is the default relative step tolerance of PETSc SNES
//  (-snes_stol). An iteration stalled on round-off moves the unknown by a few
//  units in the last place, eight orders below that bound; one that cycles,
//  diverges or creeps linearly moves it by a fraction of its size.
//
// =============================================================================

#include <cmath>
#include <format>
#include <string_view>

#include <fall_n/util/DomainError.hh>

namespace fall_n::mat {

inline constexpr double local_newton_step_tolerance = 1.0e-8;

/// Whether an iterate left at the iteration cap is known to the precision its
/// residual allows: a finite residual and a Newton correction at most
/// local_newton_step_tolerance times the norm of the unknown.
[[nodiscard]] inline bool local_newton_stalled_at_precision(
    double residual_norm,
    double newton_correction_norm,
    double unknown_norm) noexcept
{
    return std::isfinite(residual_norm)
        && newton_correction_norm <= local_newton_step_tolerance * unknown_norm;
}

namespace detail {

/// Reports a local Newton iteration that stopped without an acceptable
/// solution.
[[noreturn]] inline void throw_local_newton_failure(
    std::string_view where,
    int iterations,
    double residual_norm)
{
    throw util::DomainError(std::format(
        "{}: local Newton stopped after {} iterations with residual {:.3e}",
        where, iterations, residual_norm));
}

}  // namespace detail

}  // namespace fall_n::mat

#endif // FALL_N_LOCAL_NEWTON_ACCEPTANCE_HH
