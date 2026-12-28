// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// DynamicAnalysis integrates a problem with a mass. A problem that assembles its residual and
// its tangent stiffness, keeps its state and takes a time, and has no assemble_M, is rejected
// with the capability that it lacks.

#include <petsc.h>

#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

namespace {

struct Massless {
    using checkpoint_type = int;
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const;
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const;
    void assemble_residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r);
    void assemble_K_T(fall_n::petsc::Unknowns u, Mat K);
    void set_trial(fall_n::petsc::Unknowns u);
    void commit(fall_n::petsc::Unknowns u);
    void revert();
    void unknowns(fall_n::petsc::Unknowns u) const;
    [[nodiscard]] checkpoint_type checkpoint() const;
    void restore(const checkpoint_type& kept);
    void set_time(double t);
};

} // namespace

void integrate(Massless& problem)
{
    fall_n::DynamicAnalysis<Massless> analysis{problem};
}
