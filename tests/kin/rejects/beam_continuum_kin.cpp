// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// elem::Beam accepts only the formulations that model kin::beam::Formulation, the members the
// element calls. kin::TotalLagrangian is a continuum formulation: it has no State, Kinematics or
// make_axes of a beam.

#include <fall_n/elem/Beam.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>

using Rejected = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::TotalLagrangian>;

static_assert(sizeof(Rejected) > 0);
