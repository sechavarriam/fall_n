// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The entries of a PETSc vector that this rank holds, as bytes: petsc::detail::write_vec and
/// read_vec, which the checkpoints use for a restart file.

#include <cstddef>
#include <cstdint>
#include <format>
#include <span>

#include <petscvec.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/util/bytes.hh>

namespace fall_n::petsc::detail {

/// Appends the number of local entries of a vector and the entries; −1 for a null vector.
inline void write_vec(util::ByteWriter& out, Vec v)
{
    if (v == nullptr) {
        out.write(std::int64_t{-1});
        return;
    }
    PetscInt size = 0;
    const PetscScalar* values = nullptr;
    FALL_N_PETSC_CHECK(VecGetLocalSize(v, &size));
    FALL_N_PETSC_CHECK(VecGetArrayRead(v, &values));
    out.write(std::int64_t{size});
    out.write_all(std::span<const PetscScalar>{values, static_cast<std::size_t>(size)});
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(v, &values));
}

/// Replaces the entries of a vector with those that write_vec appended.
///
/// \param in  reader at the first byte of the vector
/// \param v   vector of the same layout, or null when the one that was written was null
/// \throws fall_n::Error of kind io when the two have other sizes
inline void read_vec(util::ByteReader& in, Vec v)
{
    std::int64_t written = 0;
    in.read(written);
    PetscInt size = -1;
    if (v != nullptr) {
        FALL_N_PETSC_CHECK(VecGetLocalSize(v, &size));
    }
    if (written != std::int64_t{size}) {
        throw fall_n::Error{
            ErrorKind::io,
            std::format("fall_n::petsc::detail::read_vec: the bytes hold a vector of {} "
                        "entries and the model has one of {}; -1 stands for none",
                        written, std::int64_t{size})};
    }
    if (v != nullptr) {
        PetscScalar* values = nullptr;
        FALL_N_PETSC_CHECK(VecGetArray(v, &values));
        in.read_all(std::span<PetscScalar>{values, static_cast<std::size_t>(size)});
        FALL_N_PETSC_CHECK(VecRestoreArray(v, &values));
    }
}

/// Replaces an owned vector that may be missing with what write_vec appended.
///
/// \tparam Owned  owned vector type with ptr(), such as petsc::OwnedUnknowns
/// \param in    reader at the first byte of the vector
/// \param v     becomes empty when the one that was written was null, and otherwise a vector of
///              the layout of `like`
/// \param like  vector of the layout, not null
/// \throws fall_n::Error of kind io when the bytes hold a vector of another size
template <typename Owned>
void read_vec(util::ByteReader& in, Owned& v, Vec like)
{
    std::int64_t written = 0;
    util::ByteReader ahead = in;
    ahead.read(written);
    v = Owned{};
    if (written >= 0) {
        FALL_N_PETSC_CHECK(VecDuplicate(like, v.ptr()));
    }
    read_vec(in, v);
}

} // namespace fall_n::petsc::detail
