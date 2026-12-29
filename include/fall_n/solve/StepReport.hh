// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Report of one requested step of an analysis that iterates, solve::StepReport, with the
/// settings and outcome of its last profile attempt, solve::StepReport::Attempt.
/// NonlinearAnalysis and DynamicAnalysis fill one per requested step and return it from report().

#include <string>

#include <fall_n/solve/Profile.hh>

namespace fall_n::solve {

/// Record of one requested step of a NonlinearAnalysis, of its solve() or of its accept(), or of
/// one time step of a DynamicAnalysis.
///
/// It holds the interval, the work the step took, and the settings and outcome of its
/// last attempt (last). The interval is in the progress p of a static path [-], and in the time
/// t of a dynamic one [T].
///
/// NonlinearAnalysis::step(), step_until() and solve_incremental() reset it at the start of
/// every requested step, NonlinearAnalysis::solve() at its start, and
/// NonlinearAnalysis::accept() replaces it.
struct StepReport {
    /// Settings and outcome of one attempt of a profile on an interval.
    ///
    /// profile is the profile of the attempt as it was given. The SNES, line-search, KSP and PC
    /// types, the SNES tolerances and the KSP reason and iteration count are read back from
    /// PETSc after the attempt, so they show what ran, the PETSc options included; the
    /// tolerances carry the names of the Profile fields they correspond to.
    struct Attempt {
        double p_start{0.0};       ///< start of the interval, p [-] or t [T]
        double p_target{0.0};      ///< end of the interval, p [-] or t [T]
        int reason{0};             ///< SNESConvergedReason
        double residual_norm{0.0}; ///< ‖R‖₂ at the end, in the units of R
        Profile profile{};         ///< profile of the attempt, as given
        std::string snes_type{};   ///< SNES type that ran (SNESGetType)
        /// Line-search type that the SNES held (SNESLineSearchGetType).
        ///
        /// A method without a line search, such as the trust region, holds one that it does
        /// not use; empty when PETSc gives no type.
        std::string line_search_type{};
        std::string ksp_type{}; ///< KSP type that ran (KSPGetType)
        std::string pc_type{};  ///< PC type that ran (PCGetType)
        /// SNES absolute residual tolerance that ran, in the units of R (SNESGetTolerances).
        double atol{0.0};
        double rtol{0.0};      ///< SNES relative residual tolerance that ran [-]
        double step_rtol{0.0}; ///< SNES relative step tolerance on ‖Δu‖₂ / ‖u‖₂ that ran [-]
        int max_iter{0};       ///< SNES iteration cap that ran
        int max_evals{0};      ///< SNES cap on residual evaluations that ran
        int ksp_reason{0};     ///< KSPConvergedReason of the last linear solve
        int ksp_num_iter{0};   ///< iterations of the last linear solve
    };

    double time_start{0.0};  ///< p [-] or t [T] at the start of the requested step
    double time_target{0.0}; ///< p [-] or t [T] requested for the step
    int num_substeps{0};     ///< accepted sub-increments (bisection halves, cut pieces)
    int bisection_depth{0};  ///< deepest bisection level of any attempt; 0 without bisection
    int num_iter{0};         ///< SNES iterations summed over the accepted sub-increments
    int num_failures{0};     ///< sub-increments on which every profile failed
    int num_attempts{0};     ///< profile attempts, accepted or not
    Attempt last{};          ///< the last attempt
    /// The step reached its target, also by small-residual acceptance or by accept().
    bool converged{false};
    /// The last attempt was accepted by the small-residual rule (earlier ones not recorded).
    bool by_residual{false};
    /// Limit on ‖R‖₂ that accepted the last attempt, units of R; 0 unless by_residual.
    double residual_limit{0.0};
};

} // namespace fall_n::solve
