// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

/// \file
/// The generalized symmetric eigenproblems that the modal and the buckling analysis solve with
/// SLEPc [HernandezRomanVidal2005_SLEPc]: solve::detail::Eigenpairs,
/// solve::detail::smallest_eigenpairs and solve::detail::critical_eigenpairs, with the measures
/// that tell an eigenvalue from the rounding of a zero, solve::detail::scaled_norm and
/// solve::detail::PositiveForm.
#pragma once

#if !defined(FALL_N_WITH_SLEPC)
#error "This analysis needs SLEPc. Install it and configure fall_n again (docs/guides/install.md)."
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <slepceps.h>

#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/ksp.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::solve::detail {

/// Eigenpairs of A x = λ B x, in the order that the solver was asked for.
struct Eigenpairs {
    std::vector<double> values{};                ///< eigenvalues λ
    std::vector<petsc::OwnedUnknowns> vectors{}; ///< eigenvectors x, xᵀ B x = 1
    bool converged{false};                       ///< every pair that was asked for converged
};

/// Starts SLEPc on the running PETSc, once. SLEPc is finalized with PETSc.
inline void start_slepc()
{
    PetscBool running = PETSC_FALSE;
    FALL_N_PETSC_CHECK(SlepcInitialized(&running));
    if (running == PETSC_FALSE) {
        FALL_N_PETSC_CHECK(SlepcInitialize(nullptr, nullptr, nullptr, nullptr));
        FALL_N_PETSC_CHECK(PetscRegisterFinalize(SlepcFinalize));
    }
}

/// Scales x so that xᵀ B x = 1 and its entry of largest magnitude is positive.
///
/// \param B  symmetric positive semidefinite matrix; not owned
/// \param x  vector, scaled in place; not owned
/// \return false, with x untouched, when xᵀ B x is not positive
inline bool normalize(Mat B, Vec x)
{
    Vec raw = nullptr;
    FALL_N_PETSC_CHECK(VecDuplicate(x, &raw));
    const petsc::OwnedVec image{raw};
    FALL_N_PETSC_CHECK(MatMult(B, x, image.get()));
    PetscScalar square = 0.0;
    FALL_N_PETSC_CHECK(VecDot(image.get(), x, &square));
    if (!(square > 0.0)) {
        return false;
    }
    PetscReal low = 0.0;
    PetscReal high = 0.0;
    FALL_N_PETSC_CHECK(VecMin(x, nullptr, &low));
    FALL_N_PETSC_CHECK(VecMax(x, nullptr, &high));
    const double sign = (-low > high) ? -1.0 : 1.0;
    FALL_N_PETSC_CHECK(VecScale(x, sign / std::sqrt(static_cast<double>(square))));
    return true;
}

/// The square roots of the diagonal of K, the scale of each unknown.
inline petsc::OwnedVec unknown_scale(Mat K)
{
    petsc::OwnedVec scale;
    FALL_N_PETSC_CHECK(MatCreateVecs(K, scale.ptr(), nullptr));
    FALL_N_PETSC_CHECK(MatGetDiagonal(K, scale.get()));
    FALL_N_PETSC_CHECK(VecSqrtAbs(scale.get()));
    return scale;
}

/// ‖D⁻¹ A D⁻¹‖_∞ with D = diag(scale): the size of A over K, without the units of the unknowns.
/// An unknown of zero scale, which K does not hold, is left out.
inline double scaled_norm(Mat A, Vec scale)
{
    petsc::OwnedVec inverse;
    FALL_N_PETSC_CHECK(VecDuplicate(scale, inverse.ptr()));
    FALL_N_PETSC_CHECK(VecCopy(scale, inverse.get()));
    FALL_N_PETSC_CHECK(VecReciprocal(inverse.get()));
    petsc::OwnedMat scaled;
    FALL_N_PETSC_CHECK(MatDuplicate(A, MAT_COPY_VALUES, scaled.ptr()));
    FALL_N_PETSC_CHECK(MatDiagonalScale(scaled.get(), inverse.get(), inverse.get()));
    PetscReal norm = 0.0;
    FALL_N_PETSC_CHECK(MatNorm(scaled.get(), NORM_INFINITY, &norm));
    return static_cast<double>(norm);
}

/// Tells whether xᵀ A x is positive beyond the rounding of its products.
///
/// The level is 1e-12 ‖D⁻¹ A D⁻¹‖_∞ ‖D x‖² with D = diag(K)^(1/2), a bound of the sum of the
/// magnitudes that xᵀ A x adds up. The scaling by D takes the units of the unknowns out, so a
/// rotation and a displacement count the same. A smooth mode over n elements is above the
/// level by a factor of the order of 1e12 / n².
class PositiveForm {
public:
    /// \param A  symmetric matrix, assembled; not owned, and it must outlive the object
    /// \param K  symmetric positive definite matrix, assembled; not owned
    PositiveForm(Mat A, Mat K) : A_{A}, scale_{unknown_scale(K)}
    {
        FALL_N_PETSC_CHECK(VecDuplicate(scale_.get(), work_.ptr()));
        level_ = 1.0e-12 * scaled_norm(A, scale_.get());
    }

    /// True when xᵀ A x is above the level.
    [[nodiscard]] bool operator()(Vec x) const
    {
        PetscReal length = 0.0;
        FALL_N_PETSC_CHECK(VecPointwiseMult(work_.get(), scale_.get(), x));
        FALL_N_PETSC_CHECK(VecNorm(work_.get(), NORM_2, &length));
        PetscScalar form = 0.0;
        FALL_N_PETSC_CHECK(MatMult(A_, x, work_.get()));
        FALL_N_PETSC_CHECK(VecDot(work_.get(), x, &form));
        return static_cast<double>(form) > level_ * static_cast<double>(length * length);
    }

private:
    Mat A_{nullptr};
    petsc::OwnedVec scale_{};
    petsc::OwnedVec work_{};
    double level_{0.0};
};

/// Gives the linear solver of an EPS a direct factorization on several ranks
/// (petsc::set_factorization). On one rank the choice of SLEPc stays.
inline void factor_on_ranks(EPS eps)
{
    PetscMPIInt num_ranks = 1;
    MPI_Comm_size(PetscObjectComm(reinterpret_cast<PetscObject>(eps)), &num_ranks);
    if (num_ranks == 1) {
        return;
    }
    ST transform = nullptr; // the three belong to the EPS
    KSP ksp = nullptr;
    PC pc = nullptr;
    FALL_N_PETSC_CHECK(EPSGetST(eps, &transform));
    FALL_N_PETSC_CHECK(STGetKSP(transform, &ksp));
    FALL_N_PETSC_CHECK(KSPSetType(ksp, KSPPREONLY));
    FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
    FALL_N_PETSC_CHECK(petsc::set_factorization(pc));
}

/// The eigenpairs of A x = λ B x with the eigenvalues closest to zero, in ascending |λ|.
///
/// A is symmetric and B symmetric positive semidefinite. The Krylov-Schur method of SLEPc
/// runs on the shifted and inverted problem (A − σ B)⁻¹ B x = θ x with the shift σ = 0, which
/// takes one direct factorization of A. The PETSc options with the prefix come last, so
/// -<prefix>eps_target moves the shift, for an A that is singular, and -<prefix>st_pc_type
/// or -<prefix>eps_tol replace the factorization or the tolerance.
///
/// A direction that B does not see (xᵀ B x = 0) has an infinite eigenvalue, which rounding
/// turns into a large one of either sign. A pair is left out when |λ| is above 1e12 over the
/// size of B relative to A (solve::detail::scaled_norm), so the pairs are fewer than count when
/// count is above the rank of B. If B is not diagonal, SLEPc may stop with an error instead,
/// for want of directions.
///
/// \param A       symmetric matrix, assembled; not owned
/// \param B       symmetric positive semidefinite matrix, assembled; not owned
/// \param count   number of pairs, positive; the size of A bounds the ones that exist
/// \param prefix  options prefix of the EPS
/// \throws petsc::Error when a SLEPc call fails, such as the factorization of a singular A or
///         an inner product by B that rounding made negative
[[nodiscard]] inline Eigenpairs smallest_eigenpairs(Mat A, Mat B, int count, const char* prefix)
{
    start_slepc();
    PetscInt rows = 0;
    FALL_N_PETSC_CHECK(MatGetSize(A, &rows, nullptr));
    const PetscInt wanted = std::min(static_cast<PetscInt>(count), rows);
    petsc::OwnedHandle<EPS, EPSDestroy> eps;
    FALL_N_PETSC_CHECK(EPSCreate(PetscObjectComm(reinterpret_cast<PetscObject>(A)), eps.ptr()));
    FALL_N_PETSC_CHECK(EPSSetOptionsPrefix(eps.get(), prefix));
    FALL_N_PETSC_CHECK(EPSSetOperators(eps.get(), A, B));
    FALL_N_PETSC_CHECK(EPSSetProblemType(eps.get(), EPS_GHEP));
    FALL_N_PETSC_CHECK(EPSSetDimensions(eps.get(), wanted, PETSC_DETERMINE, PETSC_DETERMINE));
    FALL_N_PETSC_CHECK(EPSSetTolerances(eps.get(), 1.0e-10, PETSC_DETERMINE));
    FALL_N_PETSC_CHECK(EPSSetTarget(eps.get(), 0.0));
    FALL_N_PETSC_CHECK(EPSSetWhichEigenpairs(eps.get(), EPS_TARGET_MAGNITUDE));
    ST transform = nullptr;
    FALL_N_PETSC_CHECK(EPSGetST(eps.get(), &transform));
    FALL_N_PETSC_CHECK(STSetType(transform, STSINVERT));
    factor_on_ranks(eps.get());
    FALL_N_PETSC_CHECK(EPSSetFromOptions(eps.get()));
    FALL_N_PETSC_CHECK(EPSSolve(eps.get()));

    PetscInt found = 0;
    FALL_N_PETSC_CHECK(EPSGetConverged(eps.get(), &found));
    Eigenpairs pairs;
    const double size = scaled_norm(B, unknown_scale(A).get());
    for (PetscInt k = 0; k < found && pairs.values.size() < static_cast<std::size_t>(count); ++k) {
        Vec x = nullptr;
        FALL_N_PETSC_CHECK(MatCreateVecs(A, &x, nullptr));
        petsc::OwnedUnknowns vector{x};
        PetscScalar value = 0.0;
        FALL_N_PETSC_CHECK(EPSGetEigenpair(eps.get(), k, &value, nullptr, vector, nullptr));
        const bool is_bounded = std::abs(static_cast<double>(value)) * size < 1.0e12;
        if (!is_bounded || !normalize(B, vector)) {
            continue; // a direction that B does not see
        }
        pairs.values.push_back(static_cast<double>(value));
        pairs.vectors.push_back(std::move(vector));
    }
    pairs.converged = pairs.values.size() == static_cast<std::size_t>(count);
    return pairs;
}

/// The smallest positive factors λ of K x = λ A x, in ascending order, for A = −K_σ.
///
/// K is symmetric positive definite and A symmetric without a sign, so the problem solved is
/// A x = μ K x for the largest μ = 1/λ, by the Krylov-Schur method with one direct
/// factorization of K. A pair with μ ≤ 0 is the buckling under the reversed load and is left
/// out, and so is a direction that A does not see, whose μ is zero up to rounding
/// (solve::detail::PositiveForm). Each vector is scaled to a largest entry of 1.
///
/// \param A       symmetric matrix −K_σ, assembled; not owned
/// \param K       symmetric positive definite matrix, assembled; not owned
/// \param count   number of pairs, positive
/// \param prefix  options prefix of the EPS
/// \throws petsc::Error when a SLEPc call fails, such as the factorization of a singular K
[[nodiscard]] inline Eigenpairs critical_eigenpairs(Mat A, Mat K, int count, const char* prefix)
{
    start_slepc();
    PetscInt rows = 0;
    FALL_N_PETSC_CHECK(MatGetSize(A, &rows, nullptr));
    const PetscInt wanted = std::min(static_cast<PetscInt>(count), rows);
    petsc::OwnedHandle<EPS, EPSDestroy> eps;
    FALL_N_PETSC_CHECK(EPSCreate(PetscObjectComm(reinterpret_cast<PetscObject>(A)), eps.ptr()));
    FALL_N_PETSC_CHECK(EPSSetOptionsPrefix(eps.get(), prefix));
    FALL_N_PETSC_CHECK(EPSSetOperators(eps.get(), A, K));
    FALL_N_PETSC_CHECK(EPSSetProblemType(eps.get(), EPS_GHEP));
    FALL_N_PETSC_CHECK(EPSSetDimensions(eps.get(), wanted, PETSC_DETERMINE, PETSC_DETERMINE));
    FALL_N_PETSC_CHECK(EPSSetTolerances(eps.get(), 1.0e-10, PETSC_DETERMINE));
    FALL_N_PETSC_CHECK(EPSSetWhichEigenpairs(eps.get(), EPS_LARGEST_REAL));
    // The purification divides by μ and is for a singular matrix on the right. K is definite,
    // and where μ is zero it would leave rounding in the place of the vector.
    FALL_N_PETSC_CHECK(EPSSetPurify(eps.get(), PETSC_FALSE));
    factor_on_ranks(eps.get());
    FALL_N_PETSC_CHECK(EPSSetFromOptions(eps.get()));
    FALL_N_PETSC_CHECK(EPSSolve(eps.get()));

    PetscInt found = 0;
    FALL_N_PETSC_CHECK(EPSGetConverged(eps.get(), &found));
    Eigenpairs pairs;
    const PositiveForm is_positive{A, K};
    for (PetscInt k = 0; k < found && pairs.values.size() < static_cast<std::size_t>(count); ++k) {
        Vec x = nullptr;
        FALL_N_PETSC_CHECK(MatCreateVecs(A, &x, nullptr));
        petsc::OwnedUnknowns vector{x};
        PetscScalar value = 0.0;
        FALL_N_PETSC_CHECK(EPSGetEigenpair(eps.get(), k, &value, nullptr, vector, nullptr));
        const double mu = static_cast<double>(value);
        if (!(mu > 0.0) || !is_positive(vector)) {
            break; // the rest buckle under the reversed load, or not at all
        }
        PetscReal low = 0.0;
        PetscReal high = 0.0;
        FALL_N_PETSC_CHECK(VecMin(vector, nullptr, &low));
        FALL_N_PETSC_CHECK(VecMax(vector, nullptr, &high));
        FALL_N_PETSC_CHECK(VecScale(vector, 1.0 / (-low > high ? low : high)));
        pairs.values.push_back(1.0 / mu);
        pairs.vectors.push_back(std::move(vector));
    }
    pairs.converged = pairs.values.size() == static_cast<std::size_t>(count);
    return pairs;
}

} // namespace fall_n::solve::detail
