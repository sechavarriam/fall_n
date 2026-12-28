// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// NonlinearAnalysis solves with Newton: a problem that assembles its residual and has no
// assemble_K_T is rejected with the capability that it lacks.

#include <petsc.h>

#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

namespace {

struct ResidualOnly {
    using checkpoint_type = int;
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const;
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const;
    void assemble_residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r);
    void set_trial(fall_n::petsc::Unknowns u);
    void commit(fall_n::petsc::Unknowns u);
    void revert();
    void unknowns(fall_n::petsc::Unknowns u) const;
    [[nodiscard]] checkpoint_type checkpoint() const;
    void restore(const checkpoint_type& kept);
    void set_load_factor(double lambda);
    [[nodiscard]] double load_factor() const;
    [[nodiscard]] double trial_load_factor() const;
    void reference_force(fall_n::petsc::Unknowns f) const;
};

} // namespace

void solve(ResidualOnly& problem)
{
    fall_n::NonlinearAnalysis<ResidualOnly> analysis{problem};
}
