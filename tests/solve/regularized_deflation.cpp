// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests branch selection by deflation in solve::RegularizedNewton on a one-DOF cubic.
//
// The backend R(u) = (u-1)(u-2)(u-4) has stable roots at u = 1 and u = 4 (R' > 0) and an
// unstable one at u = 2. Plain continuation from u0 = 3.8 lands on root 4; with root 4
// registered as spurious, deflation must escape it and settle on another root. The
// default (NoDeflation) path and the checkpoint()/restore() round trip are
// checked as well.

#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/RegularizedNewton.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>

#include <petsc.h>

#include "doctest.h"

#include <cmath>

using fall_n::solve::LevenbergMarquardt;
using fall_n::solve::NoDeflation;
using fall_n::solve::RegularizedOptions;
using fall_n::solve::RegularizedNewton;
using fall_n::solve::PowerDeflation;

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
double cubic(double u)
{
    return (u - 1.0) * (u - 2.0) * (u - 4.0);
}

// Toy 1-DOF continuation backend: a fixed cubic residual (control is inert, so
// advance() is a root find). Models solve::Backend.
struct CubicBackend {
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
        set1(r, cubic(get1(u)));
    }
    void K_T(fall_n::petsc::Unknowns u, Mat k) const
    {
        const double uu = get1(u);
        const double d = 3.0 * uu * uu - 14.0 * uu + 14.0; // R'(u)
        MatSetValue(k, 0, 0, d, INSERT_VALUES);
        MatAssemblyBegin(k, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(k, MAT_FINAL_ASSEMBLY);
    }
    void commit(fall_n::petsc::Unknowns, double) const {}
};

// Set the solver's current iterate to a scalar value.
template <class Solver>
void seed(Solver& s, double value)
{
    Vec v = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 1, &v);
    set1(v, value);
    s.set_solution(fall_n::petsc::Unknowns{v});
    VecDestroy(&v);
}

fall_n::solve::RegularizedOptions make_options()
{
    fall_n::solve::RegularizedOptions cfg;
    cfg.max_iter = 200;
    cfg.atol = 1.0e-9;
    return cfg;
}

} // namespace

TEST_CASE("without deflation the solver lands on the nearest stable root")
{
    fall_n::solve::RegularizedNewton<CubicBackend> solver(CubicBackend{}, make_options());
    seed(solver, 3.8);
    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", R = " << cubic(u) << ", converged = " << r.converged);
    // Converges to a root of the cubic, the high root u = 4 from 3.8.
    CHECK(std::abs(cubic(u)) < 1.0e-6);
    CHECK(std::abs(u - 4.0) < 1.0e-3);
}

TEST_CASE("deflation escapes a registered spurious root")
{
    fall_n::solve::RegularizedNewton<CubicBackend, fall_n::solve::LevenbergMarquardt,
                                     fall_n::solve::PowerDeflation>
        solver(CubicBackend{}, make_options(), fall_n::solve::LevenbergMarquardt{},
               fall_n::solve::PowerDeflation{/*power=*/2.0, /*offset=*/1.0,
                                             /*max_factor=*/50.0});
    seed(solver, 3.8);
    Vec root4 = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 1, &root4);
    set1(root4, 4.0);
    solver.add_root(fall_n::petsc::Unknowns{root4});
    VecDestroy(&root4);
    CHECK(solver.num_roots() == 1);

    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", R = " << cubic(u) << ", converged = " << r.converged);
    // Still converges to a root, away from the registered u = 4.
    CHECK(std::abs(cubic(u)) < 1.0e-6);
    CHECK(std::abs(u - 4.0) > 0.5);
}

TEST_CASE("restore_state restores the captured solution")
{
    fall_n::solve::RegularizedNewton<CubicBackend> solver(CubicBackend{}, make_options());
    seed(solver, 3.8);
    solver.advance(0.0);
    const double before = get1(solver.solution());
    const auto snapshot = solver.checkpoint();

    seed(solver, 0.5); // perturb away
    solver.advance(0.0);
    solver.restore(snapshot);
    const double after = get1(solver.solution());
    INFO("before = " << before << ", after = " << after);
    CHECK(std::abs(after - before) < 1.0e-12);
}

namespace {

// The cubic backend, counting the steps it is asked to commit.
struct CountingCubicBackend : CubicBackend {
    int accepts{0};
    void commit(fall_n::petsc::Unknowns, double) { ++accepts; }
};

} // namespace

TEST_CASE("a step that does not converge commits nothing and keeps the history")
{
    fall_n::solve::RegularizedNewton<CountingCubicBackend> solver(CountingCubicBackend{},
                                                                  make_options());
    seed(solver, 3.8);
    const auto before = solver.checkpoint();

    // With a budget of one iteration the step from 3.8 stops at u ~ 4.044,
    // |R| ~ 0.27: short of the root and above the acceptance floor.
    fall_n::solve::RegularizedOptions one_iteration = make_options();
    one_iteration.max_iter = 1;
    solver.set_options(one_iteration);
    const auto failed = solver.advance(1.0);
    INFO("u = " << get1(solver.solution()) << ", |R| = " << failed.residual);
    CHECK_FALSE(failed.converged);
    CHECK(failed.residual > 0.1);

    // Nothing reached the backend and the solver state is the one before the step.
    CHECK(solver.backend().accepts == 0);
    const auto after = solver.checkpoint();
    CHECK(get1(after.u.get()) == get1(before.u.get()));
    CHECK(get1(after.u_prev.get()) == get1(before.u_prev.get()));
    CHECK(after.time == before.time);
    CHECK(after.prior_time == before.prior_time);
    CHECK(after.num_accepted == before.num_accepted);

    // Cutting the step and retrying with the full budget converges from the
    // same start and commits exactly once.
    solver.set_options(make_options());
    const auto retried = solver.advance(0.5);
    CHECK(retried.converged);
    CHECK(solver.backend().accepts == 1);
    CHECK(std::abs(get1(solver.solution()) - 4.0) < 1.0e-6);
    CHECK(solver.checkpoint().time == 0.5);
}
