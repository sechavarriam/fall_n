// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A rule needs at least one point: a Gauss-Radau rule with none is rejected.

#include <fall_n/gauss/Radau.hh>

double integrate_one()
{
    return fall_n::gauss::Radau<0>{}([](auto) { return 1.0; });
}
