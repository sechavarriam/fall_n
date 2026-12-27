// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The only linear formulation of elem::Truss is kin::truss::SmallStrain; the small strain of a
// continuum declares is_linear and is still rejected by the concept.

#include <fall_n/elem/Truss.hh>
#include <fall_n/kin/SmallStrain.hh>

static_assert(sizeof(fall_n::elem::Truss<3, 2, fall_n::kin::SmallStrain>) > 0);
