// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the enriched continuum: xfem::Continuum compiles with the four continuum
// formulations that have shifted-Heaviside kinematics.

#include <fall_n/FiniteElement.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/xfem/Continuum.hh>

namespace {

template <typename Formulation>
using Cracked = fall_n::xfem::Continuum<fall_n::mat::Solid3D, Formulation>;

} // namespace

static_assert(fall_n::FiniteElement<Cracked<fall_n::kin::SmallStrain>>);
static_assert(fall_n::FiniteElement<Cracked<fall_n::kin::TotalLagrangian>>);
static_assert(fall_n::FiniteElement<Cracked<fall_n::kin::UpdatedLagrangian>>);
static_assert(fall_n::FiniteElement<Cracked<fall_n::kin::detail::Corotational>>);
