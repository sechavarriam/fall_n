// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `petsc::OwnedHandle`, a move-only owner of a PETSc handle, and its aliases. PETSc
/// objects are opaque handles (Vec, Mat, SNES, KSP, TS, PetscSection) released through a
/// matching `XxxDestroy(T*)` call. The template captures that ownership once, and the
/// aliases `OwnedVec`, `OwnedMat`, `OwnedKSP`, `OwnedSNES`, `OwnedTS` and `OwnedSection`
/// bind each handle type to its destroy function.

#include <petsc.h>
#include <utility> // std::exchange

namespace fall_n::petsc {

/// Move-only owner of a PETSc handle that releases it with `Destroy`.
///
/// The owner calls `Destroy(&handle)` on destruction and on `reset`, and it is empty
/// (null) when default-constructed. A PETSc destroy function drops one reference, so an
/// object that other code still references survives its owner. The owner converts
/// implicitly to `T` for use with the PETSc C API, and `ptr()` gives `&handle` for
/// creation functions, as in `DMCreateLocalVector(dm, v.ptr())`. The error code that
/// `Destroy` returns is ignored.
///
/// \tparam T       PETSc handle type, a pointer to an opaque object such as `Vec` or `Mat`.
/// \tparam Destroy PETSc destroy function for `T`, such as `VecDestroy`.
///
/// \post After a move, the source is empty.
template <class T, PetscErrorCode (*Destroy)(T*)>
class OwnedHandle {
    T h_{nullptr}; ///< Owned handle, or null when the owner is empty.

public:
    /// Empty owner.
    OwnedHandle() = default;
    /// Takes ownership of a handle.
    ///
    /// \param h Handle to own. It may be null.
    explicit OwnedHandle(T h) noexcept : h_(h) {}
    /// Releases the owned handle, if any, with `Destroy`.
    ~OwnedHandle()
    {
        if (h_)
            Destroy(&h_);
    }

    /// Takes the handle of another owner.
    ///
    /// \param other Owner to move from.
    /// \post `other` is empty.
    OwnedHandle(OwnedHandle&& other) noexcept : h_(std::exchange(other.h_, nullptr)) {}

    /// Releases the owned handle, if any, and takes the handle of another owner.
    ///
    /// Self-assignment does nothing.
    ///
    /// \param other Owner to move from.
    /// \return This owner.
    /// \post `other` is empty unless it is this owner.
    OwnedHandle& operator=(OwnedHandle&& other) noexcept
    {
        if (this != &other) {
            if (h_)
                Destroy(&h_);
            h_ = std::exchange(other.h_, nullptr);
        }
        return *this;
    }

    /// Not copyable, so each handle has one owner.
    OwnedHandle(const OwnedHandle&) = delete;
    /// Not copy-assignable, so each handle has one owner.
    OwnedHandle& operator=(const OwnedHandle&) = delete;

    /// Owned handle, without transfer of ownership. Null when the owner is empty.
    [[nodiscard]] T get() const noexcept { return h_; }
    /// Address of the owned handle, for PETSc creation functions that write a handle.
    ///
    /// It does not release the current handle, so a creation call through it on an owner
    /// that is not empty leaks one reference to the previous object.
    ///
    /// \pre The owner is empty when a handle is written through the pointer. Assumed,
    ///      not checked.
    [[nodiscard]] T* ptr() noexcept { return &h_; }
    /// Converts to the owned handle for direct use in the PETSc C API.
    operator T() const noexcept { return h_; }
    /// Tells whether the owner holds a handle.
    explicit operator bool() const noexcept { return h_ != nullptr; }

    /// Gives up ownership without releasing the handle.
    ///
    /// \return The handle, which the caller must release.
    /// \post The owner is empty.
    [[nodiscard]] T release() noexcept { return std::exchange(h_, nullptr); }
    /// Releases the owned handle, if any, with `Destroy`.
    ///
    /// \post The owner is empty.
    void reset() noexcept
    {
        if (h_)
            Destroy(&h_);
        h_ = nullptr;
    }
    /// Releases the owned handle, if any, and takes ownership of another one.
    ///
    /// Passing the handle that is already owned keeps it alive.
    ///
    /// \param h Handle to own. It may be null.
    /// \post `get() == h`.
    void reset(T h) noexcept
    {
        if (h_ && h_ != h)
            Destroy(&h_);
        h_ = h;
    }
};

} // namespace fall_n::petsc

namespace fall_n::petsc {

/// Owner of a PETSc DM, released with `DMDestroy`.
using OwnedDM = OwnedHandle<DM, DMDestroy>;

} // namespace fall_n::petsc

namespace fall_n::petsc {

/// Owner of a PETSc KSP linear solver, released with `KSPDestroy`.
using OwnedKSP = OwnedHandle<KSP, KSPDestroy>;

} // namespace fall_n::petsc

namespace fall_n::petsc {

/// Owner of a PETSc Mat, released with `MatDestroy`.
using OwnedMat = OwnedHandle<Mat, MatDestroy>;

} // namespace fall_n::petsc

namespace fall_n::petsc {

/// Owner of a PETSc SNES nonlinear solver, released with `SNESDestroy`.
using OwnedSNES = OwnedHandle<SNES, SNESDestroy>;

} // namespace fall_n::petsc

namespace fall_n::petsc {

/// Owner of a PetscSection, which maps points to their degrees of freedom and offsets,
/// released with `PetscSectionDestroy`.
using OwnedSection = OwnedHandle<PetscSection, PetscSectionDestroy>;

} // namespace fall_n::petsc

namespace fall_n::petsc {

/// Owner of a PETSc TS time stepper, released with `TSDestroy`.
using OwnedTS = OwnedHandle<TS, TSDestroy>;

} // namespace fall_n::petsc

namespace fall_n::petsc {

/// Owner of a PETSc Vec, released with `VecDestroy`.
using OwnedVec = OwnedHandle<Vec, VecDestroy>;

} // namespace fall_n::petsc
