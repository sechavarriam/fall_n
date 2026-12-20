// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The fourth parameter of elem::Shell is the kinematic formulation. A type without the members of
// a shell formulation in that slot does not model kin::shell::Formulation.

#include <fall_n/elem/Shell.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>

namespace {

struct NotAFormulation {};

} // namespace

using Rejected =
    fall_n::elem::Shell<4, fall_n::mat::Shell3D, fall_n::kin::shell::MITC4Shear, NotAFormulation>;

static_assert(sizeof(Rejected) > 0);
