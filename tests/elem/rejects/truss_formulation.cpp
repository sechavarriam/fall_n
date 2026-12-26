// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// elem::Truss takes a kin::truss::Formulation as its kinematics; a type that is none, here a
// continuum formulation, is rejected by the concept.

#include <fall_n/elem/Truss.hh>
#include <fall_n/kin/TotalLagrangian.hh>

static_assert(sizeof(fall_n::elem::Truss<3, 2, fall_n::kin::TotalLagrangian>) > 0);
