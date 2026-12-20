// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The Stroud conical product rule is built for simplices of dimension 1 to 3; dimension 4 is
// rejected.

#include <cstddef>

#include <fall_n/gauss/ConicalProduct.hh>

std::size_t count_points()
{
    return fall_n::gauss::make_conical<4>(2).num_points;
}
