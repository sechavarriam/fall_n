// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The line rules sum the values of their integrand like the Legendre rule, so an integrand that
// returns nothing is rejected with the same message.

#include <fall_n/gauss/Lobatto.hh>

void integrate_nothing()
{
    fall_n::gauss::Lobatto<3>{}([](auto) {});
}
