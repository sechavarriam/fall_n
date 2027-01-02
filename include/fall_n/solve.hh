// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of the analyses and of namespace fall_n::solve, in dependency order: the
/// Model; the step protocols (observers, control laws, step directors, Steppable, bordered
/// Newton, step adaptation); the damping models; the engines LinearAnalysis,
/// NonlinearAnalysis, DynamicAnalysis, ExplicitAnalysis, ModalAnalysis, BucklingAnalysis and
/// solve::ArcLength; solve::AnalysisDirector, which chains analyses, with its triggers; and the
/// failure criteria of elements. It declares nothing itself.

#include <cstddef>
#include <petsc.h>

// ── 1. Model, on which every analysis works ─────────────────────────────
#include <fall_n/Model.hh>

// ── 2. Step protocols and value types ───────────────────────────────────
#include <fall_n/solve/bordered/detail/dense.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/adapt_steps.hh>
#include <fall_n/solve/bordered/newton.hh>
#include <fall_n/solve/bordered/linearize.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/Steps.hh>
#include <fall_n/solve/TimeSpan.hh>

// ── 3. Damping models of the dynamic analysis ───────────────────────────
#include <fall_n/solve/Damping.hh>

// ── 4. Analysis engines ─────────────────────────────────────────────────
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/ExplicitAnalysis.hh>
#if defined(FALL_N_WITH_SLEPC)
#include <fall_n/BucklingAnalysis.hh>
#include <fall_n/ModalAnalysis.hh>
#endif
#include <fall_n/solve/ArcLength.hh>
#include <fall_n/solve/Problem.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/solve/StepReport.hh>
#include <fall_n/solve/RegularizedNewton.hh>
#include <fall_n/solve/EnergyMinimizer.hh>

// ── 5. Chaining of analyses and its triggers ────────────────────────────
#include <fall_n/solve/AnalysisDirector.hh>
#include <fall_n/solve/Trigger.hh>

// ── 6. Failure criteria of elements and the damage tracker ──────────────
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/PointDemand.hh>
