// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `petsc::DMLocalVector`, a local work vector borrowed from a DM for the lifetime of a
/// scope and returned to it when the scope ends.

#include <petscdm.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::petsc {

/// Local work vector borrowed from a DM for the lifetime of a scope.
///
/// `DMGetLocalVector` lends a vector that must go back through `DMRestoreLocalVector`. A
/// DM destroyed with a vector still out reports an error, and each vector not returned
/// makes a later borrow allocate another one. This guard returns the vector when the
/// scope ends, also when an exception leaves it, for instance a `DomainError` that
/// the solver survives. It is neither copyable nor movable.
///
/// The borrowed vector is a DOF field of the DM: the guard converts to `petsc::DofField`,
/// and never to `petsc::Unknowns`.
class DMLocalVector {
    DM dm_{nullptr}; ///< DM that lent the vector. Not owned.
    Vec v_{nullptr}; ///< Borrowed local vector.

public:
    /// Borrows a local vector from a DM.
    ///
    /// \param dm DM that lends the vector. Not owned. It must outlive this object.
    /// \throws petsc::Error when `DMGetLocalVector` fails.
    explicit DMLocalVector(DM dm) : dm_(dm) { FALL_N_PETSC_CHECK(DMGetLocalVector(dm_, &v_)); }
    /// Returns the vector to the DM. The error code of `DMRestoreLocalVector` is ignored.
    ~DMLocalVector()
    {
        if (v_)
            static_cast<void>(DMRestoreLocalVector(dm_, &v_));
    }

    /// Not copyable, so the vector is returned once.
    DMLocalVector(const DMLocalVector&) = delete;
    /// Not copy-assignable, so the vector is returned once.
    DMLocalVector& operator=(const DMLocalVector&) = delete;

    /// The borrowed vector, a handle without ownership, valid while this object lives.
    [[nodiscard]] Vec get() const noexcept { return v_; }
    /// Converts to the borrowed vector for direct use in PETSc calls.
    operator Vec() const noexcept { return v_; }
    /// Converts to the handle of the borrowed vector, a DOF field of the DM.
    operator DofField() const noexcept { return DofField{v_}; }
};

} // namespace fall_n::petsc
