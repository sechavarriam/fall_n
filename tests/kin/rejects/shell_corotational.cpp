// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// kin::shell::Corotational is kept out of the public surface (known limitation T2): its tension
// stiffness does not have the units of the element tangent. The tag models
// kin::shell::Formulation, so the static_assert of elem::Shell that names the limitation is the
// diagnostic.

#include <fall_n/elem/Shell.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>

using Rejected = fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::Corotational>;

static_assert(sizeof(Rejected) > 0);
