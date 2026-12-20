// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the quadrature rules: the largest table of each family, a tensor-product
// Legendre rule, the default rule of the quadratic tetrahedron and the conical product rule in
// three dimensions, with integrands that return a value.

#include <cstddef>

#include <fall_n/gauss/ConicalProduct.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/gauss/Radau.hh>
#include <fall_n/gauss/SimplexRule.hh>

double integrate_one()
{
    const auto one = [](auto) { return 1.0; };
    return fall_n::gauss::Legendre<20>{}(one) + fall_n::gauss::Legendre<2, 3, 4>{}(one) +
           fall_n::gauss::Lobatto<10>{}(one) + fall_n::gauss::Radau<10>{}(one) +
           fall_n::gauss::Radau<10, fall_n::gauss::Endpoint::right>{}(one);
}

static_assert(fall_n::gauss::SimplexRule<3, 2>::num_points > 0);

std::size_t count_points()
{
    return fall_n::gauss::make_conical<3>(2).num_points;
}
