// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that solve::EnergyMinimizer minimises the incremental potential instead of seeking a residual zero.
//
//   Quadratic SPD  Pi = 1/2 uT A u - bT u  ->  TAO lands on A^-1 b.
//   Double well    Pi = (u^2-1)^2          ->  from u0 = 0.1 TAO descends to a
//   minimiser (|u| = 1) and never stops at the maximum u = 0, even though u = 0
//   is a residual zero (R = 4u(u^2-1) = 0 there). This is what an energy-driven
//   step gains over a residual-driven one at a softening reversal.

#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/EnergyMinimizer.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>

#include <petsc.h>

#include "doctest.h"

#include <cmath>

using fall_n::solve::EnergyMinimizer;

namespace {

double get1(Vec v)
{
    const PetscScalar* a = nullptr;
    VecGetArrayRead(v, &a);
    const double x = PetscRealPart(a[0]);
    VecRestoreArrayRead(v, &a);
    return x;
}
void set1(Vec v, double val)
{
    VecSetValue(v, 0, val, INSERT_VALUES);
    VecAssemblyBegin(v);
    VecAssemblyEnd(v);
}

// Pi(u) = 1/2 (2 u0^2 + 3 u1^2) - (2 u0 + 3 u1);  A = diag(2,3), b = (2,3).
struct QuadraticBackend {
    static constexpr PetscInt N = 2;
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const
    {
        Vec v = nullptr;
        VecCreateSeq(PETSC_COMM_SELF, N, &v);
        VecSet(v, 0.0);
        return fall_n::petsc::OwnedUnknowns(v);
    }
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const
    {
        Mat k = nullptr;
        MatCreateSeqDense(PETSC_COMM_SELF, N, N, nullptr, &k);
        MatZeroEntries(k);
        return fall_n::petsc::OwnedMat(k);
    }
    void apply_control(double) const {}
    void residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r) const
    {
        const PetscScalar* a = nullptr;
        VecGetArrayRead(u, &a);
        const double u0 = PetscRealPart(a[0]), u1 = PetscRealPart(a[1]);
        VecRestoreArrayRead(u, &a);
        VecSetValue(r, 0, 2.0 * u0 - 2.0, INSERT_VALUES);
        VecSetValue(r, 1, 3.0 * u1 - 3.0, INSERT_VALUES);
        VecAssemblyBegin(r);
        VecAssemblyEnd(r);
    }
    void K_T(fall_n::petsc::Unknowns, Mat k) const
    {
        MatSetValue(k, 0, 0, 2.0, INSERT_VALUES);
        MatSetValue(k, 1, 1, 3.0, INSERT_VALUES);
        MatSetValue(k, 0, 1, 0.0, INSERT_VALUES);
        MatSetValue(k, 1, 0, 0.0, INSERT_VALUES);
        MatAssemblyBegin(k, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(k, MAT_FINAL_ASSEMBLY);
    }
    void commit(fall_n::petsc::Unknowns, double) const {}
    [[nodiscard]] double incremental_energy(fall_n::petsc::Unknowns u,
                                            fall_n::petsc::Unknowns uref) const
    {
        return pi(u) - pi(uref);
    }
    static double pi(Vec u)
    {
        const PetscScalar* a = nullptr;
        VecGetArrayRead(u, &a);
        const double u0 = PetscRealPart(a[0]), u1 = PetscRealPart(a[1]);
        VecRestoreArrayRead(u, &a);
        return 0.5 * (2.0 * u0 * u0 + 3.0 * u1 * u1) - (2.0 * u0 + 3.0 * u1);
    }
};

// Pi(u) = (u^2 - 1)^2 ;  R = 4u(u^2-1) ;  K = 12u^2 - 4.
struct DoubleWellBackend {
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const
    {
        Vec v = nullptr;
        VecCreateSeq(PETSC_COMM_SELF, 1, &v);
        VecSet(v, 0.0);
        return fall_n::petsc::OwnedUnknowns(v);
    }
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const
    {
        Mat k = nullptr;
        MatCreateSeqDense(PETSC_COMM_SELF, 1, 1, nullptr, &k);
        MatZeroEntries(k);
        return fall_n::petsc::OwnedMat(k);
    }
    void apply_control(double) const {}
    void residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r) const
    {
        const double x = get1(u);
        set1(r, 4.0 * x * (x * x - 1.0));
    }
    void K_T(fall_n::petsc::Unknowns u, Mat k) const
    {
        const double x = get1(u);
        MatSetValue(k, 0, 0, 12.0 * x * x - 4.0, INSERT_VALUES);
        MatAssemblyBegin(k, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(k, MAT_FINAL_ASSEMBLY);
    }
    void commit(fall_n::petsc::Unknowns, double) const {}
    [[nodiscard]] double incremental_energy(fall_n::petsc::Unknowns u,
                                            fall_n::petsc::Unknowns uref) const
    {
        const double a = get1(u), b = get1(uref);
        return (a * a - 1.0) * (a * a - 1.0) - (b * b - 1.0) * (b * b - 1.0);
    }
};

} // namespace

TEST_CASE("quadratic SPD potential is minimised at A^-1 b")
{
    fall_n::solve::EnergyMinimizer<QuadraticBackend> solver(QuadraticBackend{});
    const auto r = solver.advance(0.0);
    const PetscScalar* a = nullptr;
    VecGetArrayRead(solver.solution(), &a);
    const double u0 = PetscRealPart(a[0]), u1 = PetscRealPart(a[1]);
    VecRestoreArrayRead(solver.solution(), &a);

    // A^-1 b = (1, 1)
    CHECK(std::abs(u0 - 1.0) < 1.0e-5);
    CHECK(std::abs(u1 - 1.0) < 1.0e-5);
    // Converged on the residual floor
    CHECK(r.converged);
}

TEST_CASE("double well from 0.1 reaches a minimiser and not the maximum")
{
    fall_n::solve::EnergyMinimizer<DoubleWellBackend> solver(DoubleWellBackend{});
    Vec s = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 1, &s);
    set1(s, 0.1);
    solver.set_solution(fall_n::petsc::Unknowns{s});
    VecDestroy(&s);

    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", |R| = " << r.residual << ", converged = " << r.converged);

    // A well minimiser |u| = 1
    CHECK(std::abs(std::abs(u) - 1.0) < 1.0e-4);
    // Not stalled at the maximum u = 0, a residual zero
    CHECK(std::abs(u) > 0.5);
}
