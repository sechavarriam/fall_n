// Tests branch selection by deflation in RegularizedNewtonContinuation on a one-DOF cubic.
//
// The backend R(u) = (u-1)(u-2)(u-4) has stable roots at u = 1 and u = 4 (R' > 0) and an
// unstable one at u = 2. Plain continuation from u0 = 3.8 lands on root 4; with root 4
// registered as spurious, deflation must escape it and settle on another root. The
// default (NoDeflation) path and the capture_state()/restore_state() round trip are
// checked as well.

#include "src/analysis/RegularizedNewtonContinuation.hh"
#include "src/petsc/PetscRaii.hh"

#include <petsc.h>

#include "doctest.h"

#include <cmath>

using fall_n::solve::LevenbergMarquardt;
using fall_n::solve::NoDeflation;
using fall_n::solve::RegularizedNewtonConfig;
using fall_n::solve::RegularizedNewtonContinuation;
using fall_n::solve::ShermanMorrisonDeflation;

namespace {

double get1(Vec v) {
    const PetscScalar* a = nullptr;
    VecGetArrayRead(v, &a);
    const double x = PetscRealPart(a[0]);
    VecRestoreArrayRead(v, &a);
    return x;
}
void set1(Vec v, double val) {
    VecSetValue(v, 0, val, INSERT_VALUES);
    VecAssemblyBegin(v);
    VecAssemblyEnd(v);
}
double cubic(double u) { return (u - 1.0) * (u - 2.0) * (u - 4.0); }

// Toy 1-DOF continuation backend: a fixed cubic residual (control is inert, so
// advance_to() is a root find). Models ContinuationBackend.
struct CubicBackend {
    [[nodiscard]] fall_n::petsc::OwnedVec create_vector() const {
        Vec v = nullptr;
        VecCreateSeq(PETSC_COMM_SELF, 1, &v);
        VecSet(v, 0.0);
        return fall_n::petsc::OwnedVec(v);
    }
    [[nodiscard]] fall_n::petsc::OwnedMat create_matrix() const {
        Mat k = nullptr;
        MatCreateSeqDense(PETSC_COMM_SELF, 1, 1, nullptr, &k);
        MatZeroEntries(k);
        return fall_n::petsc::OwnedMat(k);
    }
    void apply_control(double) const {}
    void residual(Vec u, Vec r) const { set1(r, cubic(get1(u))); }
    void tangent(Vec u, Mat k) const {
        const double uu = get1(u);
        const double d = 3.0 * uu * uu - 14.0 * uu + 14.0;   // R'(u)
        MatSetValue(k, 0, 0, d, INSERT_VALUES);
        MatAssemblyBegin(k, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(k, MAT_FINAL_ASSEMBLY);
    }
    void accept(Vec, double) const {}
};

// Set the solver's current iterate to a scalar value.
template <class Solver>
void seed(Solver& s, double value) {
    Vec v = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 1, &v);
    set1(v, value);
    s.set_solution(v);
    VecDestroy(&v);
}

fall_n::solve::RegularizedNewtonConfig make_config() {
    fall_n::solve::RegularizedNewtonConfig cfg;
    cfg.max_newton = 200;
    cfg.tol_abs = 1.0e-9;
    return cfg;
}

}  // namespace

TEST_CASE("without deflation the solver lands on the nearest stable root") {
    fall_n::solve::RegularizedNewtonContinuation<CubicBackend> solver(CubicBackend{}, make_config());
    seed(solver, 3.8);
    const auto r = solver.advance_to(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", R = " << cubic(u) << ", converged = " << r.converged);
    // Converges to a root of the cubic, the high root u = 4 from 3.8.
    CHECK(std::abs(cubic(u)) < 1.0e-6);
    CHECK(std::abs(u - 4.0) < 1.0e-3);
}

TEST_CASE("deflation escapes a registered spurious root") {
    fall_n::solve::RegularizedNewtonContinuation<CubicBackend, fall_n::solve::LevenbergMarquardt,
                                  fall_n::solve::ShermanMorrisonDeflation>
        solver(CubicBackend{}, make_config(), fall_n::solve::LevenbergMarquardt{},
               fall_n::solve::ShermanMorrisonDeflation{/*power=*/2.0, /*shift=*/1.0,
                                        /*tau_max=*/50.0});
    seed(solver, 3.8);
    Vec root4 = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 1, &root4);
    set1(root4, 4.0);
    solver.register_spurious_root(root4);
    VecDestroy(&root4);
    CHECK(solver.spurious_root_count() == 1);

    const auto r = solver.advance_to(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", R = " << cubic(u) << ", converged = " << r.converged);
    // Still converges to a root, away from the registered u = 4.
    CHECK(std::abs(cubic(u)) < 1.0e-6);
    CHECK(std::abs(u - 4.0) > 0.5);
}

TEST_CASE("restore_state restores the captured solution") {
    fall_n::solve::RegularizedNewtonContinuation<CubicBackend> solver(CubicBackend{}, make_config());
    seed(solver, 3.8);
    solver.advance_to(0.0);
    const double before = get1(solver.solution());
    const auto snapshot = solver.capture_state();

    seed(solver, 0.5);          // perturb away
    solver.advance_to(0.0);
    solver.restore_state(snapshot);
    const double after = get1(solver.solution());
    INFO("before = " << before << ", after = " << after);
    CHECK(std::abs(after - before) < 1.0e-12);
}

namespace {

// The cubic backend, counting the steps it is asked to commit.
struct CountingCubicBackend : CubicBackend {
    int accepts{0};
    void accept(Vec, double) { ++accepts; }
};

}  // namespace

TEST_CASE("a step that does not converge commits nothing and keeps the history") {
    fall_n::solve::RegularizedNewtonContinuation<CountingCubicBackend> solver(
        CountingCubicBackend{}, make_config());
    seed(solver, 3.8);
    const auto before = solver.capture_state();

    // With a budget of one iteration the step from 3.8 stops at u ~ 4.044,
    // |R| ~ 0.27: short of the root and above the acceptance floor.
    fall_n::solve::RegularizedNewtonConfig one_iteration = make_config();
    one_iteration.max_newton = 1;
    solver.set_config(one_iteration);
    const auto failed = solver.advance_to(1.0);
    INFO("u = " << get1(solver.solution()) << ", |R| = " << failed.residual);
    CHECK_FALSE(failed.converged);
    CHECK(failed.residual > 0.1);

    // Nothing reached the backend and the solver state is the one before the step.
    CHECK(solver.backend().accepts == 0);
    const auto after = solver.capture_state();
    CHECK(get1(after.u.get()) == get1(before.u.get()));
    CHECK(get1(after.u_prev.get()) == get1(before.u_prev.get()));
    CHECK(after.p_curr == before.p_curr);
    CHECK(after.p_prev == before.p_prev);
    CHECK(after.accepted == before.accepted);

    // Cutting the step and retrying with the full budget converges from the
    // same start and commits exactly once.
    solver.set_config(make_config());
    const auto retried = solver.advance_to(0.5);
    CHECK(retried.converged);
    CHECK(solver.backend().accepts == 1);
    CHECK(std::abs(get1(solver.solution()) - 4.0) < 1.0e-6);
    CHECK(solver.capture_state().p_curr == 0.5);
}
