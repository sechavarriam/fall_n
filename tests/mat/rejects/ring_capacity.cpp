// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A material instance that keeps the last Capacity strains needs Capacity > 0.

#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/Plasticity.hh>

using Rejected = fall_n::mat::RingMaterial<fall_n::mat::J2Plasticity<fall_n::mat::Uniaxial>, 0>;

static_assert(sizeof(Rejected) > 0);
