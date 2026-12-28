// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// petsc::to_dof_field goes from the unknowns to a DOF field. With the arguments the other
// way round the call does not compile.

#include <fall_n/petsc/vec.hh>

namespace {

void backwards(DM dm, fall_n::petsc::Unknowns unknowns, fall_n::petsc::DofField field)
{
    fall_n::petsc::to_dof_field(dm, field, INSERT_VALUES, unknowns);
}

} // namespace
