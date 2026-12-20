// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// kin::Corotational is experimental (known limitation T3): every use of the name warns through
// [[deprecated]]. This target compiles with -Werror=deprecated-declarations, so the warning
// stops the build and its message, which says "experimental", is the diagnostic.

#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>

using Requested = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::Corotational>;

static_assert(sizeof(Requested) > 0);
