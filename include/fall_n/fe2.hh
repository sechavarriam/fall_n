// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of fall_n::fe2, two-scale analysis: the coupled model, bridges, sites, local
/// models, homogenization and relaxation. It declares nothing itself.

#include <fall_n/fe2/LocalKind.hh>
#include <fall_n/fe2/Activation.hh>
#include <fall_n/fe2/Executor.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/TangentOptions.hh>
#include <fall_n/fe2/VtkOptions.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Relaxation.hh>
#include <fall_n/fe2/RuntimeOptions.hh>
#include <fall_n/fe2/AnalysisOptions.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/GapScales.hh>
#include <fall_n/fe2/RankExecutor.hh>
#include <fall_n/fe2/tangent_floor.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/ContinuumLocalOptions.hh>
#include <fall_n/fe2/VtkReport.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/CrackSnapshot.hh>
#include <fall_n/fe2/SolveReport.hh>
#include <fall_n/fe2/history/Sample.hh>
#include <fall_n/fe2/PatchSpec.hh>
#include <fall_n/fe2/XfemPatch.hh>
#include <fall_n/fe2/XfemLocal.hh>
#include <fall_n/fe2/LocalVariant.hh>
