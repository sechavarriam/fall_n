// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// solve::detail::record_attempt, which writes the settings and the outcome of one attempt of a
/// solve::Profile into a solve::StepReport. NonlinearAnalysis and DynamicAnalysis call it.

#include <string>

#include <petscsnes.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/StepReport.hh>

namespace fall_n::solve::detail {

/// Records one attempt in report.
///
/// It counts the attempt; reads the SNES, line-search, KSP and PC types, the SNES tolerances and
/// the reason and iterations of the last KSP solve back from PETSc; and copies the label and the
/// other settings of its profile, the SNES reason, ‖R‖₂ and the verdict.
///
/// \param snes        solver that ran the attempt; not owned
/// \param report      report that receives it, in last and in the count of attempts
/// \param profile     profile of the attempt
/// \param reason      SNES reason at the end of the attempt
/// \param norm        ‖R‖₂ at the end of the attempt, units of R
/// \param acceptance  verdict on the attempt
inline void record_attempt(SNES snes,
                           StepReport& report,
                           const Profile& profile,
                           SNESConvergedReason reason,
                           double norm,
                           const Acceptance& acceptance)
{
    // A type that PETSc has not set reads as an empty string.
    const auto name = [](const char* type) {
        return type != nullptr ? std::string{type} : std::string{};
    };
    report.num_attempts += 1;
    report.last.profile = profile;

    SNESType snes_type{nullptr};
    FALL_N_PETSC_CHECK(SNESGetType(snes, &snes_type));
    report.last.snes_type = name(snes_type);
    SNESLineSearch line_search{nullptr};
    FALL_N_PETSC_CHECK(SNESGetLineSearch(snes, &line_search));
    SNESLineSearchType line_search_type{nullptr};
    FALL_N_PETSC_CHECK(SNESLineSearchGetType(line_search, &line_search_type));
    report.last.line_search_type = name(line_search_type);
    PetscReal snes_atol{0.0};
    PetscReal snes_rtol{0.0};
    PetscReal snes_stol{0.0};
    PetscInt snes_max_iter{0};
    PetscInt snes_max_evals{0};
    FALL_N_PETSC_CHECK(SNESGetTolerances(snes, &snes_atol, &snes_rtol, &snes_stol, &snes_max_iter,
                                         &snes_max_evals));
    report.last.atol = static_cast<double>(snes_atol);
    report.last.rtol = static_cast<double>(snes_rtol);
    report.last.step_rtol = static_cast<double>(snes_stol);
    report.last.max_iter = static_cast<int>(snes_max_iter);
    report.last.max_evals = static_cast<int>(snes_max_evals);

    KSP ksp{nullptr};
    FALL_N_PETSC_CHECK(SNESGetKSP(snes, &ksp));
    KSPType ksp_type{nullptr};
    FALL_N_PETSC_CHECK(KSPGetType(ksp, &ksp_type));
    report.last.ksp_type = name(ksp_type);
    PC pc{nullptr};
    FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
    PCType pc_type{nullptr};
    FALL_N_PETSC_CHECK(PCGetType(pc, &pc_type));
    report.last.pc_type = name(pc_type);
    KSPConvergedReason ksp_reason{KSP_CONVERGED_ITERATING};
    PetscInt ksp_iterations{0};
    FALL_N_PETSC_CHECK(KSPGetConvergedReason(ksp, &ksp_reason));
    FALL_N_PETSC_CHECK(KSPGetIterationNumber(ksp, &ksp_iterations));
    report.last.ksp_reason = static_cast<int>(ksp_reason);
    report.last.ksp_num_iter = static_cast<int>(ksp_iterations);
    report.last.reason = static_cast<int>(reason);
    report.last.residual_norm = norm;
    report.by_residual = acceptance.by_residual;
    report.residual_limit = acceptance.residual_limit;
}

} // namespace fall_n::solve::detail
