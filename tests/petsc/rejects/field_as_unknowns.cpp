// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A DOF field is no vector of unknowns: building a petsc::Unknowns from a petsc::DofField
// selects a deleted constructor, also though both convert to a raw Vec.

#include <fall_n/petsc/vec.hh>

namespace {

void cross(fall_n::petsc::DofField field)
{
    [[maybe_unused]] const fall_n::petsc::Unknowns rejected{field};
}

} // namespace
