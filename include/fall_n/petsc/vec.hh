// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The two vector spaces of a discrete model as two types: petsc::Unknowns, a vector with one
/// entry per unknown, and petsc::DofField, a vector with one entry per degree of freedom, with
/// their owners petsc::OwnedUnknowns and petsc::OwnedDofField, the factories
/// petsc::make_unknowns, petsc::make_dof_field and petsc::duplicate, and the passages
/// petsc::to_dof_field and petsc::to_unknowns between the two spaces.

#include <petscdm.h>
#include <petscvec.h>

#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>

namespace fall_n::petsc {

class DofField;
class OwnedUnknowns;
class OwnedDofField;
class DMLocalVector;

/// A vector in the layout of the unknowns of a discrete model; a handle without ownership.
///
/// The layout has one entry per unknown: the free degrees of freedom, each owned by one rank.
/// It is the space in which a solver works, the one of a PETSc global vector
/// [PETScUsersManual2026]. The unknowns u live in it, and so do the vectors a solver pairs
/// with them: a residual r, an external force, an increment.
///
/// The other space of a model is that of petsc::DofField, with one entry per degree of
/// freedom, the constrained and the ghost ones included. The two are distinct types so that a
/// vector of one cannot stand where the other is expected:
///
/// - an Unknowns is built from a raw `Vec` only explicitly, which is the place where a program
///   states in which space a vector lives;
/// - it converts to `Vec` implicitly, for the PETSc C API;
/// - it cannot be built from a DofField, from its owner or from a petsc::DMLocalVector.
///
/// The handle is a pointer: copying it copies no entries, and it does not keep the vector
/// alive.
class Unknowns {
    Vec v_{nullptr}; ///< the vector, not owned; null for an empty handle

public:
    /// Empty handle.
    Unknowns() = default;

    /// Handle of v, stated to be in the layout of the unknowns.
    ///
    /// \param v  vector in the layout of the unknowns, not owned; it may be null
    /// \pre v has the layout of the unknowns (not checked)
    explicit Unknowns(Vec v) noexcept : v_{v} {}

    /// A DOF field is no vector of unknowns: use petsc::to_unknowns.
    explicit Unknowns(const DofField&) = delete;
    /// The owner of a DOF field holds no vector of unknowns.
    explicit Unknowns(const OwnedDofField&) = delete;
    /// A borrowed local vector is no vector of unknowns.
    explicit Unknowns(const DMLocalVector&) = delete;

    /// The vector, without ownership. Null for an empty handle.
    [[nodiscard]] Vec get() const noexcept { return v_; }
    /// Converts to the vector for direct use in the PETSc C API.
    operator Vec() const noexcept { return v_; }
    /// Tells whether the handle names a vector.
    explicit operator bool() const noexcept { return v_ != nullptr; }
};

/// A field over the degrees of freedom of a discrete model; a handle without ownership.
///
/// The layout has one entry per degree of freedom that a rank sees: the free ones, which are
/// the unknowns, the constrained ones with their prescribed values, and the ghosts. It is the
/// space in which an element or a term reads the field and adds its share, the one of a PETSc
/// local vector [PETScUsersManual2026]. The total displacement lives in it, and so do the
/// internal force before its assembly, the nodal loads and the prescribed values.
///
/// It follows the rules of petsc::Unknowns: explicit from a raw `Vec`, implicit to `Vec`, and
/// never built from a vector of unknowns or from its owner.
class DofField {
    Vec v_{nullptr}; ///< the vector, not owned; null for an empty handle

public:
    /// Empty handle.
    DofField() = default;

    /// Handle of v, stated to be a DOF field.
    ///
    /// \param v  local vector of the DM, not owned; it may be null
    /// \pre v has the local layout of the DM (not checked)
    explicit DofField(Vec v) noexcept : v_{v} {}

    /// A vector of unknowns is no DOF field: use petsc::to_dof_field.
    explicit DofField(const Unknowns&) = delete;
    /// The owner of a vector of unknowns holds no DOF field.
    explicit DofField(const OwnedUnknowns&) = delete;

    /// The vector, without ownership. Null for an empty handle.
    [[nodiscard]] Vec get() const noexcept { return v_; }
    /// Converts to the vector for direct use in the PETSc C API.
    operator Vec() const noexcept { return v_; }
    /// Tells whether the handle names a vector.
    explicit operator bool() const noexcept { return v_ != nullptr; }
};

/// Move-only owner of a vector in the layout of the unknowns.
///
/// It destroys the vector with `VecDestroy`, as petsc::OwnedVec does, and it converts
/// implicitly to petsc::Unknowns, the handle that the library passes around, and to `Vec`.
class OwnedUnknowns {
    OwnedVec v_{}; ///< the owned vector

public:
    /// Empty owner.
    OwnedUnknowns() = default;

    /// Takes ownership of v, stated to be in the layout of the unknowns.
    ///
    /// \param v  vector to own; it may be null
    /// \pre v has the layout of the unknowns (not checked)
    explicit OwnedUnknowns(Vec v) noexcept : v_{v} {}

    /// The owned vector, without transfer of ownership. Null when the owner is empty.
    [[nodiscard]] Vec get() const noexcept { return v_.get(); }
    /// Address of the owned handle, for a PETSc creation function that writes a handle.
    ///
    /// \pre the owner is empty when a handle is written through the pointer (not checked)
    [[nodiscard]] Vec* ptr() noexcept { return v_.ptr(); }
    /// Converts to the handle of the owned vector.
    operator Unknowns() const noexcept { return Unknowns{v_.get()}; }
    /// Converts to the owned vector for direct use in the PETSc C API.
    operator Vec() const noexcept { return v_.get(); }
    /// Tells whether the owner holds a vector.
    explicit operator bool() const noexcept { return static_cast<bool>(v_); }
    /// Gives up ownership without destroying the vector.
    ///
    /// \return the vector, which the caller must destroy
    [[nodiscard]] Vec release() noexcept { return v_.release(); }
    /// Destroys the owned vector, if any.
    void reset() noexcept { v_.reset(); }
};

/// Move-only owner of a DOF field.
///
/// It destroys the vector with `VecDestroy`, as petsc::OwnedVec does, and it converts
/// implicitly to petsc::DofField, the handle that the library passes around, and to `Vec`.
class OwnedDofField {
    OwnedVec v_{}; ///< the owned vector

public:
    /// Empty owner.
    OwnedDofField() = default;

    /// Takes ownership of v, stated to be a DOF field.
    ///
    /// \param v  vector to own; it may be null
    /// \pre v has the local layout of the DM (not checked)
    explicit OwnedDofField(Vec v) noexcept : v_{v} {}

    /// The owned vector, without transfer of ownership. Null when the owner is empty.
    [[nodiscard]] Vec get() const noexcept { return v_.get(); }
    /// Address of the owned handle, for a PETSc creation function that writes a handle.
    ///
    /// \pre the owner is empty when a handle is written through the pointer (not checked)
    [[nodiscard]] Vec* ptr() noexcept { return v_.ptr(); }
    /// Converts to the handle of the owned vector.
    operator DofField() const noexcept { return DofField{v_.get()}; }
    /// Converts to the owned vector for direct use in the PETSc C API.
    operator Vec() const noexcept { return v_.get(); }
    /// Tells whether the owner holds a vector.
    explicit operator bool() const noexcept { return static_cast<bool>(v_); }
    /// Gives up ownership without destroying the vector.
    ///
    /// \return the vector, which the caller must destroy
    [[nodiscard]] Vec release() noexcept { return v_.release(); }
    /// Destroys the owned vector, if any.
    void reset() noexcept { v_.reset(); }
};

/// A new vector in the layout of the unknowns of dm, set to zero.
///
/// \param dm  DM with its section installed
/// \throws petsc::Error when a PETSc call fails
[[nodiscard]] inline OwnedUnknowns make_unknowns(DM dm)
{
    OwnedUnknowns v;
    FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, v.ptr()));
    FALL_N_PETSC_CHECK(VecSet(v, 0.0));
    return v;
}

/// A new DOF field of dm, set to zero.
///
/// \param dm  DM with its section installed
/// \throws petsc::Error when a PETSc call fails
[[nodiscard]] inline OwnedDofField make_dof_field(DM dm)
{
    OwnedDofField v;
    FALL_N_PETSC_CHECK(DMCreateLocalVector(dm, v.ptr()));
    FALL_N_PETSC_CHECK(VecSet(v, 0.0));
    return v;
}

/// A new vector with the layout of v, in the space of v. The entries are not copied
/// (`VecDuplicate`).
///
/// \param v  vector whose layout is copied; not null
/// \throws petsc::Error when `VecDuplicate` fails
[[nodiscard]] inline OwnedUnknowns duplicate(Unknowns v)
{
    OwnedUnknowns copy;
    FALL_N_PETSC_CHECK(VecDuplicate(v, copy.ptr()));
    return copy;
}

/// A new DOF field with the layout of v. The entries are not copied (`VecDuplicate`).
///
/// \param v  DOF field whose layout is copied; not null
/// \throws petsc::Error when `VecDuplicate` fails
[[nodiscard]] inline OwnedDofField duplicate(DofField v)
{
    OwnedDofField copy;
    FALL_N_PETSC_CHECK(VecDuplicate(v, copy.ptr()));
    return copy;
}

/// Passes a vector of unknowns to a DOF field (`DMGlobalToLocal`).
///
/// With INSERT_VALUES every free and ghost entry of `to` takes the value of its unknown. The
/// constrained entries of `to` have no unknown and are not written.
///
/// \param dm    DM that lays out both vectors
/// \param from  vector of unknowns, read
/// \param mode  INSERT_VALUES or ADD_VALUES
/// \param to    DOF field, written
/// \throws petsc::Error when the scatter fails
inline void to_dof_field(DM dm, Unknowns from, InsertMode mode, DofField to)
{
    FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, from, mode, to));
}

/// Passes a DOF field to a vector of unknowns (`DMLocalToGlobal`).
///
/// With ADD_VALUES every unknown of `to` receives the sum of the entries of `from` that
/// belong to it, which is how the internal force of the elements is assembled. The
/// constrained entries of `from` have no unknown and are left out.
///
/// \param dm    DM that lays out both vectors
/// \param from  DOF field, read
/// \param mode  INSERT_VALUES or ADD_VALUES
/// \param to    vector of unknowns, written
/// \throws petsc::Error when the scatter fails
inline void to_unknowns(DM dm, DofField from, InsertMode mode, Unknowns to)
{
    FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, from, mode, to));
}

} // namespace fall_n::petsc

namespace fall_n::petsc::detail {

/// An argument that converts to petsc::DofField and to nothing else.
///
/// A requires-expression that calls a member with it holds for a parameter of type
/// DofField and fails for a raw `Vec`, which a DofField itself would reach through its
/// implicit conversion. It is never defined: it is used in unevaluated operands only.
struct AsDofField {
    /// The only conversion of the argument.
    operator DofField() const noexcept;
};

/// An argument that converts to petsc::Unknowns and to nothing else. See AsDofField.
struct AsUnknowns {
    /// The only conversion of the argument.
    operator Unknowns() const noexcept;
};

/// An argument that converts to a raw `Vec` and to nothing else.
///
/// A requires-expression that calls a member with it holds for a parameter of type `Vec` and
/// fails for petsc::DofField or petsc::Unknowns, whose constructors from `Vec` are explicit.
/// It tells apart a member that kept the raw signature of fall_n 0.2.
struct AsRawVec {
    /// The only conversion of the argument.
    operator Vec() const noexcept;
};

} // namespace fall_n::petsc::detail
