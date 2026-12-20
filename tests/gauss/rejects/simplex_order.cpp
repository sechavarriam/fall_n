// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// gauss::SimplexRule has default rules for simplices of dimension 1 to 3 and elements of order
// 1 or 2; a cubic tetrahedron has none.

#include <fall_n/gauss/SimplexRule.hh>

static_assert(fall_n::gauss::SimplexRule<3, 3>::num_points > 0);
