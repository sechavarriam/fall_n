// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// petsc::detail::FieldPair, two DOF fields of one layout that exchange their contents in
/// constant time by exchanging their arrays, while each keeps its handle. A model keeps its
/// accepted and its trial displacement in one.

#include <utility>

#include <petscvec.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::petsc::detail {

/// Two DOF fields of one layout, a front one and a back one, that exchange their contents
/// without copying them.
///
/// A reader keeps the handle of the front field, and that handle must name the same vector
/// for the life of the pair. exchange() therefore leaves the two `Vec` where they are and
/// exchanges the arrays under them: with `VecPlaceArray` each vector takes the array of the
/// other, and with `VecResetArray` each returns to its own, in turn [PETScUsersManual2026].
/// The exchange costs no pass over the entries and changes no handle.
///
/// The exchange of arrays is that of a standard sequential vector (VECSEQ), which is what a
/// local vector of a DM is. For a vector of another type exchange() copies the back field
/// into the front one instead, and exchanges_arrays() tells which of the two it does.
///
/// The pair owns its two vectors. It is movable and not copyable.
class FieldPair {
    OwnedDofField front_{};             ///< the field whose handle a reader keeps
    OwnedDofField back_{};              ///< the other field
    PetscScalar* front_array_{nullptr}; ///< the array that front_ allocated; not owned here
    PetscScalar* back_array_{nullptr};  ///< the array that back_ allocated; not owned here
    bool crossed_{false};               ///< true while each vector holds the array of the other
    bool by_arrays_{false};             ///< true when exchange() exchanges arrays

    /// The address of the array that a vector allocated.
    ///
    /// VecRestoreArray sets the pointer it is given to null, so the address is kept in a copy.
    [[nodiscard]] static PetscScalar* own_array_(Vec v)
    {
        PetscScalar* taken = nullptr;
        FALL_N_PETSC_CHECK(VecGetArray(v, &taken));
        PetscScalar* const kept = taken;
        FALL_N_PETSC_CHECK(VecRestoreArray(v, &taken));
        return kept;
    }

    /// Returns each vector to its own array; the error codes are ignored, for the destructor.
    void uncross_() noexcept
    {
        if (crossed_ && front_ && back_) {
            static_cast<void>(VecResetArray(front_));
            static_cast<void>(VecResetArray(back_));
        }
        crossed_ = false;
    }

public:
    /// Empty pair.
    FieldPair() = default;

    /// Two zero fields with the layout of a given one.
    ///
    /// \param layout  DOF field whose layout both fields take; not null
    /// \throws petsc::Error when a PETSc call fails
    explicit FieldPair(DofField layout) : front_{duplicate(layout)}, back_{duplicate(layout)}
    {
        FALL_N_PETSC_CHECK(VecSet(front_, 0.0));
        FALL_N_PETSC_CHECK(VecSet(back_, 0.0));

        PetscBool sequential = PETSC_FALSE;
        FALL_N_PETSC_CHECK(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(front_.get()),
                                                  VECSEQ, &sequential));
        by_arrays_ = sequential == PETSC_TRUE;
        if (by_arrays_) {
            front_array_ = own_array_(front_);
            back_array_ = own_array_(back_);
        }
    }

    /// Returns each vector to its own array before the two are destroyed.
    ~FieldPair() { uncross_(); }

    /// Takes the fields of another pair, in the state of its exchange.
    FieldPair(FieldPair&& other) noexcept
        : front_{std::move(other.front_)},
          back_{std::move(other.back_)},
          front_array_{std::exchange(other.front_array_, nullptr)},
          back_array_{std::exchange(other.back_array_, nullptr)},
          crossed_{std::exchange(other.crossed_, false)},
          by_arrays_{std::exchange(other.by_arrays_, false)}
    {
    }

    /// Releases its fields and takes those of another pair. Self-assignment does nothing.
    FieldPair& operator=(FieldPair&& other) noexcept
    {
        if (this != &other) {
            uncross_();
            front_ = std::move(other.front_);
            back_ = std::move(other.back_);
            front_array_ = std::exchange(other.front_array_, nullptr);
            back_array_ = std::exchange(other.back_array_, nullptr);
            crossed_ = std::exchange(other.crossed_, false);
            by_arrays_ = std::exchange(other.by_arrays_, false);
        }
        return *this;
    }

    /// Not copyable: the pair owns its two vectors.
    FieldPair(const FieldPair&) = delete;
    /// Not copy-assignable: the pair owns its two vectors.
    FieldPair& operator=(const FieldPair&) = delete;

    /// The front field. Its handle names the same vector for the life of the pair.
    [[nodiscard]] DofField front() const noexcept { return front_; }
    /// The back field. Its handle names the same vector for the life of the pair.
    [[nodiscard]] DofField back() const noexcept { return back_; }
    /// True when exchange() exchanges the arrays, false when it copies.
    [[nodiscard]] bool exchanges_arrays() const noexcept { return by_arrays_; }

    /// Makes the front field hold what the back field holds.
    ///
    /// With exchanges_arrays() the two fields exchange their arrays, so the back field holds
    /// afterward what the front one held, and no entry is copied. Otherwise the back field is
    /// copied into the front one and keeps its entries.
    ///
    /// \pre no array of either field is out through VecGetArray or VecGetArrayRead (not
    ///      checked): such a pointer would keep naming the memory that changes hands
    /// \throws petsc::Error when a PETSc call fails
    void exchange()
    {
        if (!by_arrays_) {
            FALL_N_PETSC_CHECK(VecCopy(back_, front_));
            return;
        }
        if (crossed_) {
            FALL_N_PETSC_CHECK(VecResetArray(front_));
            FALL_N_PETSC_CHECK(VecResetArray(back_));
        } else {
            FALL_N_PETSC_CHECK(VecPlaceArray(front_, back_array_));
            FALL_N_PETSC_CHECK(VecPlaceArray(back_, front_array_));
        }
        crossed_ = !crossed_;
    }
};

} // namespace fall_n::petsc::detail
