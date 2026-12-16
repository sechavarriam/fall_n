#pragma once

// =============================================================================
//  Analysis Module — aggregator header
// =============================================================================
//
//  Includes the complete analysis framework in dependency order:
//
//    1. Model (prerequisite)
//    2. Concepts and value types (AnalysisObserver, IncrementalControl,
//       StepDirector, SteppableSolver)
//    3. Damping models
//    4. Solver engines (LinearAnalysis, NonlinearAnalysis, DynamicAnalysis)
//    5. Orchestration (AnalysisDirector)
//    6. Damage criterion (DamageCriterion)
//
// =============================================================================

#include <cstddef>
#include <petsc.h>

// ── 1. Model (prerequisite) ─────────────────────────────────────────────
#include <fall_n/Model.hh>

// ── 2. Concepts and value types ─────────────────────────────────────────
#include <fall_n/solve/Route.hh>
#include <fall_n/solve/bordered/detail/dense.hh>
#include "src/analysis/ComputationalModelSliceAudit.hh"
#include "src/analysis/ComputationalScopeAudit.hh"
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/adapt_steps.hh>
#include <fall_n/solve/bordered/newton.hh>
#include <fall_n/solve/bordered/linearize.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>

// ── 3. Damping models ───────────────────────────────────────────────────
#include <fall_n/solve/Damping.hh>

// ── 4. Solver engines ───────────────────────────────────────────────────
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/solve/ArcLength.hh>

// ── 5. Orchestration ────────────────────────────────────────────────────
#include <fall_n/solve/AnalysisDirector.hh>
#include <fall_n/solve/Trigger.hh>

// ── 6. Damage criterion ─────────────────────────────────────────────────
#include <fall_n/solve/DemandCriterion.hh>
