// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Report of one local solve (SolveReport), with the route the solve took (SolveRoute) and the
/// cause of a failure (FailureCause).

#include <array>
#include <cstddef>
#include <string_view>

#include <Eigen/Dense>
#include <petscsys.h>

#include <fall_n/util/Label.hh>

namespace fall_n::fe2 {

/// Which solve branch of a local model produced a SolveReport.
///
/// The labels of labels(SolveRoute) are written to JSON and CSV files.
enum class SolveRoute {
    /// No solve has run, or the local model could not be initialized.
    not_run,
    /// First solve of a persistent local model: the face displacements are ramped from zero in
    /// increments, fixed or adaptive.
    first_ramp,
    /// First solve taken as a single step.
    first_single,
    /// Later solve that applies the whole macro increment in one Newton solve.
    full_step,
    /// Later solve through adaptive pseudo-time substeps.
    substepped
};

/// Why a local solve failed.
///
/// The labels of labels(FailureCause) are written to JSON and CSV files.
enum class FailureCause {
    /// The solve converged.
    none,
    /// Newton diverged for a reason not listed below.
    newton_diverged,
    /// The residual left its domain of definition (SNES_DIVERGED_FUNCTION_DOMAIN), or the local
    /// model could not be initialized.
    function_domain,
    /// A linear solve inside Newton failed (SNES_DIVERGED_LINEAR_SOLVE, SNES_DIVERGED_INNER).
    linear_solve,
    /// Adaptive substepping reached its smallest step fraction.
    min_fraction,
    /// Adaptive substepping exceeded its substep budget.
    max_steps
};

/// Labels of SolveRoute written to JSON and CSV files; the strings are an output schema.
[[nodiscard]] constexpr std::array<util::Label<SolveRoute>, 5> labels(SolveRoute) noexcept
{
    using enum SolveRoute;
    return {{{not_run, "not_run"},
             {first_ramp, "first_solve_ramp"},
             {first_single, "first_solve_single_step"},
             {full_step, "subsequent_full_step"},
             {substepped, "subsequent_adaptive_step"}}};
}
static_assert(util::is_complete(labels(SolveRoute{})));

/// Label of `stage` from labels(SolveRoute).
[[nodiscard]] constexpr std::string_view to_string(SolveRoute stage) noexcept
{
    return util::to_string(stage);
}

/// Labels of FailureCause written to JSON and CSV files; the strings are an output schema.
[[nodiscard]] constexpr std::array<util::Label<FailureCause>, 6> labels(FailureCause) noexcept
{
    using enum FailureCause;
    return {{{none, "none"},
             {newton_diverged, "newton_diverged"},
             {function_domain, "function_domain"},
             {linear_solve, "linear_solve_failed"},
             {min_fraction, "adaptive_min_fraction_reached"},
             {max_steps, "adaptive_substep_budget_exceeded"}}};
}
static_assert(util::is_complete(labels(FailureCause{})));

/// Label of `cause` from labels(FailureCause).
[[nodiscard]] constexpr std::string_view to_string(FailureCause cause) noexcept
{
    return util::to_string(cause);
}

/// Report of one solve of a local model.
///
/// The local models fill the route, failure and counter fields as their solve branch defines
/// them. Stress and strain follow the Voigt order (xx, yy, zz, yz, xz, xy) of the local model's global frame,
/// with engineering shear strains γ_ij = 2 ε_ij. The coupling analysis reads `converged`.
struct SolveReport {
    /// The solve reached its target.
    bool converged{false};
    /// Solve branch that ran.
    SolveRoute route{SolveRoute::not_run};
    /// Cause of the failure; none when converged.
    FailureCause failure{FailureCause::none};
    /// Converged reason of the last Newton solve as PETSc SNES reports it (positive converged,
    /// negative diverged, and SNES_CONVERGED_SNORM_RELATIVE a stop by the size of the step, which
    /// did not converge); a value set by the local model under the regularized engine [-].
    int reason{0};
    /// Newton iterations of the last Newton solve [-].
    PetscInt num_iter{0};
    /// Residual norm ‖F‖ of the last Newton solve [F].
    double residual_norm{0.0};
    /// Substeps completed [-].
    int num_substeps{0};
    /// Substep bisections [-].
    int num_cuts{0};
    /// Attempts to finish the tail of an adaptive ramp after it stalled [-].
    int num_rescues{0};
    /// Fraction of the step reached, in [0, 1] [-].
    double progress{0.0};
    /// Fraction of the step at which the tail rescue was triggered [-].
    double rescue_progress{0.0};
    /// Adaptive substepping was active.
    bool substepped{false};
    /// Target fraction of the substep that failed; equals progress when the solve converged [-].
    double failed_target{0.0};
    /// Size of the failed substep as a fraction of the step [-].
    double failed_step{0.0};
    /// Smallest substep fraction used [-].
    double min_step{0.0};
    /// Index of the failed substep, counted from 1; 0 when the solve converged [-].
    int failed_index{0};
    /// Material points with at least one active crack [-].
    int num_cracked{0};
    /// Largest number of cracks at one material point [-].
    int max_cracks{0};

    /// Largest absolute value of a displacement DOF of the local state vector, over the entries
    /// owned by this process [L].
    double max_displacement{0.0};

    /// Largest von Mises stress over the material points [F/L²].
    double max_von_mises{0.0};

    /// Mean stress over the material points, (σ_xx, σ_yy, σ_zz, τ_yz, τ_xz, τ_xy) [F/L²].
    Eigen::Vector<double, 6> avg_stress = Eigen::Vector<double, 6>::Zero();

    /// Mean strain over the material points, (ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy) [-].
    Eigen::Vector<double, 6> avg_strain = Eigen::Vector<double, 6>::Zero();

    /// Secant ratio ⟨σ⟩₀ / ⟨ε⟩₀ of the first Voigt components [F/L²]; 0 when |⟨ε⟩₀| ≤ 10⁻¹⁵.
    double E_eff{0.0};

    /// Secant ratio ⟨τ_xy⟩ / ⟨γ_xy⟩ of the last Voigt components [F/L²]; 0 when
    /// |⟨γ_xy⟩| ≤ 10⁻¹⁵.
    double G_eff{0.0};

    /// Number of material points in the means [-].
    std::size_t num_points{0};
};

} // namespace fall_n::fe2
