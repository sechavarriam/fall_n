#ifndef FALL_N_PETSC_ELEMENT_MATRIX_HH
#define FALL_N_PETSC_ELEMENT_MATRIX_HH

// Adding element matrices to PETSc matrices.
//
// PETSc reads the value array of MatSetValues row by row (MAT_ROW_ORIENTED),
// while Eigen stores a matrix column by column unless it is declared RowMajor.
// Passing the data() of a column-major Eigen matrix adds its transpose, which
// is harmless for a symmetric matrix and wrong for every other one (tangents
// of non-associated or secant material laws, homogenized section tangents,
// corotational elements away from equilibrium).

#include <cassert>
#include <span>

#include <Eigen/Core>
#include <petscmat.h>

namespace fall_n::petsc {

/// Adds the square element matrix K to A at the local DOF indices `dofs`
/// (MatSetValuesLocal with ADD_VALUES), copying K in row order first.
template <typename Derived>
[[nodiscard]] PetscErrorCode add_matrix(Mat A, std::span<const PetscInt> dofs,
                                        const Eigen::MatrixBase<Derived>& K)
{
    using RowMajor =
        Eigen::Matrix<PetscScalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    assert(K.rows() == static_cast<Eigen::Index>(dofs.size()) && K.rows() == K.cols());
    const RowMajor values = K;
    const auto n = static_cast<PetscInt>(dofs.size());
    return MatSetValuesLocal(A, n, dofs.data(), n, dofs.data(), values.data(), ADD_VALUES);
}

}  // namespace fall_n::petsc

#endif // FALL_N_PETSC_ELEMENT_MATRIX_HH
