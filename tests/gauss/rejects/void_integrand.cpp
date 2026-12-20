// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A quadrature rule sums the values of its integrand, so an integrand that returns nothing is
// rejected.

#include <fall_n/gauss/Legendre.hh>

void integrate_nothing()
{
    fall_n::gauss::Legendre<2, 2>{}([](auto) {});
}
