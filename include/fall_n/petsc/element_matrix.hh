// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `petsc::add_matrix`, which adds a dense element matrix to a PETSc matrix in row order.
/// PETSc reads the value array of MatSetValues row by row (MAT_ROW_ORIENTED), while Eigen
/// stores a matrix column by column unless it is declared RowMajor. Passing the data() of
/// a column-major Eigen matrix adds its transpose, which is harmless for a symmetric
/// matrix and wrong for every other one (tangents of non-associated or secant material
/// laws, homogenized section tangents, corotational elements away from equilibrium).

#include <cassert>
#include <span>

#include <Eigen/Core>
#include <petscmat.h>

namespace fall_n::petsc {

/// Adds a square element matrix to a PETSc matrix at local DOF indices, in row order.
///
/// K is first copied into a row-major matrix of `PetscScalar`, so its entry (i, j) lands
/// at row `dofs[i]` and column `dofs[j]` of A whatever the storage order of K. The call is
/// `MatSetValuesLocal` with ADD_VALUES, so A needs a local-to-global mapping, and the
/// caller assembles A afterward as for any MatSetValues call.
///
/// A(dofs[i], dofs[j]) += K(i, j)
///
/// \tparam Derived Eigen expression type of K.
/// \param  A    Matrix that receives the entries. Not owned.
/// \param  dofs Local DOF index of each row and column of K.
/// \param  K    Square element matrix with one row and one column per entry of `dofs`.
/// \return The error code of `MatSetValuesLocal`.
/// \pre `K.rows() == dofs.size()` and K is square. Checked by `assert` in debug builds.
template <typename Derived>
[[nodiscard]] PetscErrorCode
add_matrix(Mat A, std::span<const PetscInt> dofs, const Eigen::MatrixBase<Derived>& K)
{
    using RowMajor = Eigen::Matrix<PetscScalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    assert(K.rows() == static_cast<Eigen::Index>(dofs.size()) && K.rows() == K.cols());
    const RowMajor values = K;
    const auto n = static_cast<PetscInt>(dofs.size());
    return MatSetValuesLocal(A, n, dofs.data(), n, dofs.data(), values.data(), ADD_VALUES);
}

} // namespace fall_n::petsc
