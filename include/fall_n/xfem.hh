// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of fall_n::xfem, the cracked continuum: level sets, crack planes, enriched
/// degrees of freedom, the enriched element, cohesive laws and bars that cross a crack. It
/// declares nothing itself.

#include <fall_n/xfem/EnrichedDisplacement.hh>
#include <fall_n/xfem/Formulation.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>
#include <fall_n/xfem/jump.hh>
#include <fall_n/xfem/cohesive_law.hh>
#include <fall_n/xfem/surface.hh>
#include <fall_n/xfem/Continuum.hh>
#include <fall_n/xfem/EnrichedRebarTie.hh>
#include <fall_n/xfem/RebarBridge.hh>
