// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// elem::Continuum accepts only the formulations that model kin::Formulation, the members the
// element calls. A shell formulation has no b_matrix, evaluate or is_spatial of a continuum.

#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>

using Rejected = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::shell::SmallRotation>;

static_assert(sizeof(Rejected) > 0);
