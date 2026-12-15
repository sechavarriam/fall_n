#ifndef FALL_N_LOCAL_NEWTON_ACCEPTANCE_HH
#define FALL_N_LOCAL_NEWTON_ACCEPTANCE_HH

/// \file
/// When the iterate of a local Newton iteration that reached its cap may still be used, and
/// how an unusable one is reported: the relative step tolerance mat::step_rtol, the stall test
/// mat::is_stalled and mat::detail::throw_failure, which throws fall_n::util::DomainError so
/// the global solver shortens the step.

#include <cmath>
#include <format>
#include <string_view>

#include <fall_n/util/DomainError.hh>

namespace fall_n::mat {

/// Relative step tolerance of the stall test: the Newton correction at an accepted iterate is
/// at most step_rtol times the norm of the unknown [-].
///
/// The value 1e-8 is the default relative step tolerance of PETSc SNES (-snes_stol)
/// [PETScUsersManual2026]. It leaves the iterate known to about eight significant digits. An
/// iteration stalled on round-off moves the unknown by a few units in the last place, about
/// eight orders below the bound; one that cycles, diverges or converges linearly moves it by a
/// fraction of its size.
inline constexpr double step_rtol = 1.0e-8;

/// Whether an iterate left at the iteration cap is known to the precision its residual allows.
///
/// A local Newton iteration converges when its residual norm drops below the solver
/// tolerance. One that reaches the cap first is still usable when the residual is finite and
/// the Newton correction at the returned iterate is at most step_rtol times the norm of the
/// unknown: the residual left over is then the round-off of its evaluation, as for a stress
/// residual in Pa, which cannot drop below an absolute 1e-12.
///
/// \param residual_norm           norm of the residual at the iterate, in the residual's units
/// \param newton_correction_norm  norm of the Newton correction at the iterate, in the
///                                unknown's units
/// \param unknown_norm            norm of the iterate, in the unknown's units
/// \return true when the residual is finite and the correction is at most
///         step_rtol · unknown_norm; a zero unknown passes only with a zero correction
[[nodiscard]] inline bool is_stalled(
    double residual_norm,
    double newton_correction_norm,
    double unknown_norm) noexcept
{
    return std::isfinite(residual_norm)
        && newton_correction_norm <= step_rtol * unknown_norm;
}

namespace detail {

/// Reports a local Newton iteration that stopped without an acceptable solution.
///
/// \param where          name of the local update, first in the message
/// \param iterations     Newton corrections applied
/// \param residual_norm  residual norm at the last iterate
/// \throws fall_n::util::DomainError  always, with the message
///         "<where>: local Newton stopped after <iterations> iterations with residual <r>"
[[noreturn]] inline void throw_failure(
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
