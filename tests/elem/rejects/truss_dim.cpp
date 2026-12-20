// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// elem::Truss supports planar and spatial models only; a one-dimensional space is rejected.

#include <fall_n/elem/Truss.hh>

static_assert(sizeof(fall_n::elem::Truss<1>) > 0);
