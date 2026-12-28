// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// solve::Problem borrows its problem: a handle of a temporary would dangle, and it does not
// compile.

#include <petsc.h>

#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Problem.hh>

namespace {

struct Small {
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const;
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const;
    void assemble_residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r);
    void assemble_K_T(fall_n::petsc::Unknowns u, Mat K);
    void set_trial(fall_n::petsc::Unknowns u);
    void commit(fall_n::petsc::Unknowns u);
    void revert();
    void unknowns(fall_n::petsc::Unknowns u) const;
};

} // namespace

fall_n::solve::Problem borrow()
{
    return fall_n::solve::Problem{Small{}};
}
