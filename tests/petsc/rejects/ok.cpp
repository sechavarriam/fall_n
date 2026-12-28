// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the rejections of this directory: the same constructs with the vector of
// the right space compile. A raw Vec enters through an explicit handle, the passage goes from
// the unknowns to a DOF field, a term with petsc::DofField parameters models
// elem::ResidualTerm, and fall_n::Model takes an element whose gather takes a petsc::DofField.

#include <cstddef>

#include <petsc.h>

#include <Eigen/Dense>

#include <fall_n/Model.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/petsc/vec.hh>

namespace {

void read(fall_n::petsc::DofField) {}

struct TypedTerm {
    void add_K(Mat) {}
    void add_internal_force(fall_n::petsc::DofField, fall_n::petsc::DofField) {}
    void add_K_T(fall_n::petsc::DofField, Mat) {}
    void commit(fall_n::petsc::DofField) {}
    void revert() {}
};

struct TypedGatherer {
    using space_type = fall_n::mat::Solid3D;
    static constexpr std::size_t ndof = 3;
    Eigen::VectorXd gather(fall_n::petsc::DofField) const { return {}; }
};

} // namespace

// With external linkage, so that the compiler keeps it without a caller.
void pass(Vec raw, DM dm, fall_n::petsc::Unknowns unknowns, fall_n::petsc::DofField field)
{
    read(fall_n::petsc::DofField{raw});
    [[maybe_unused]] const fall_n::petsc::Unknowns stated{raw};
    fall_n::petsc::to_dof_field(dm, unknowns, INSERT_VALUES, field);
    fall_n::petsc::to_unknowns(dm, field, ADD_VALUES, unknowns);
}

static_assert(fall_n::elem::ResidualTerm<TypedTerm>);

using Accepted = fall_n::Model<TypedGatherer>;

static_assert(sizeof(Accepted) > 0);
