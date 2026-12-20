// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The Gauss-Lobatto tables hold 1 to 10 points; 11 points are rejected.

#include <fall_n/gauss/Lobatto.hh>

double integrate_one()
{
    return fall_n::gauss::Lobatto<11>{}([](auto) { return 1.0; });
}
