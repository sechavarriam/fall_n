// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The local Newton solver needs room for at least one correction, so an iteration cap of zero
// is rejected.

#include <fall_n/mat/Newton.hh>

fall_n::mat::Newton<0> make_solver()
{
    return {};
}
