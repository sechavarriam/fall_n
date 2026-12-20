// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the line elements without a formulation parameter: elem::Truss in 2D and
// 3D with two and three nodes, and elem::TimoshenkoBeam with two to four nodes.

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>

static_assert(fall_n::FiniteElement<fall_n::elem::Truss<2>>);
static_assert(fall_n::FiniteElement<fall_n::elem::Truss<3>>);
static_assert(fall_n::FiniteElement<fall_n::elem::Truss<3, 3>>);
static_assert(fall_n::FiniteElement<fall_n::elem::TimoshenkoBeam<2>>);
static_assert(fall_n::FiniteElement<fall_n::elem::TimoshenkoBeam<3>>);
static_assert(fall_n::FiniteElement<fall_n::elem::TimoshenkoBeam<4>>);
