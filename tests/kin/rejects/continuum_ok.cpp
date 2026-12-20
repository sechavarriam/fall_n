// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the continuum family: elem::Continuum compiles with the four continuum
// formulations. The corotational one is named through its implementation
// kin::detail::Corotational, and this target compiles with -Werror=deprecated-declarations, so
// the experimental warning comes only from a request through kin::Corotational.

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>

namespace {

template <typename Formulation>
using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, Formulation>;

} // namespace

static_assert(fall_n::FiniteElement<Solid<fall_n::kin::SmallStrain>>);
static_assert(fall_n::FiniteElement<Solid<fall_n::kin::TotalLagrangian>>);
static_assert(fall_n::FiniteElement<Solid<fall_n::kin::UpdatedLagrangian>>);
static_assert(fall_n::FiniteElement<Solid<fall_n::kin::detail::Corotational>>);
