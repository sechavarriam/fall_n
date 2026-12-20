// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// elem::Shell accepts only the formulations that model kin::shell::Formulation, the members the
// element calls. kin::beam::Corotational is a beam formulation: it has is_linear but no
// make_axes of a shell cell.

#include <fall_n/elem/Shell.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>

using Rejected = fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::beam::Corotational>;

static_assert(sizeof(Rejected) > 0);
