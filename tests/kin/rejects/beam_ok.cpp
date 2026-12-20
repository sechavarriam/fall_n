// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the beam family: elem::Beam compiles with the two beam formulations, in 2D
// and 3D.

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/spaces.hh>

namespace {

namespace beam = fall_n::kin::beam;
using fall_n::elem::Beam;
using fall_n::mat::Timoshenko2D;
using fall_n::mat::Timoshenko3D;

} // namespace

static_assert(fall_n::FiniteElement<Beam<Timoshenko3D, 3, beam::SmallRotation>>);
static_assert(fall_n::FiniteElement<Beam<Timoshenko3D, 3, beam::Corotational>>);
static_assert(fall_n::FiniteElement<Beam<Timoshenko2D, 2, beam::SmallRotation>>);
static_assert(fall_n::FiniteElement<Beam<Timoshenko2D, 2, beam::Corotational>>);
