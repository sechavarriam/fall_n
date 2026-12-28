// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A raw Vec does not say in which space it lives: a parameter of type petsc::DofField does
// not take it without the explicit petsc::DofField{raw}.

#include <fall_n/petsc/vec.hh>

namespace {

void read(fall_n::petsc::DofField) {}

void pass(Vec raw)
{
    read(raw);
}

} // namespace
