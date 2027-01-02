// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the energy line search and the proximal steps of solve::RegularizedNewton.
//
// On the double well Pi(u) = (u^2-1)^2 the residual R = grad Pi = 4u(u^2-1) has a
// root at u=0 that is a maximum of Pi: plain LM from u0=0.15 walks straight into it.
// With the energy line search on, every step that raises Pi is backtracked and
// finally rejected, so the solver refuses the maximum. The healthy paths are also
// checked: descent inside a good basin converges, the cubic benchmark is unaffected,
// and with the gate off an energy-capable backend reproduces the plain backend
// bit-exactly.

#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/RegularizedNewton.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>

#include <petsc.h>

#include "doctest.h"

#include <cmath>

using fall_n::solve::RegularizedOptions;
using fall_n::solve::RegularizedNewton;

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

double well_pi(double u)
{
    const double q = u * u - 1.0;
    return q * q;
}
double cubic(double u)
{
    return (u - 1.0) * (u - 2.0) * (u - 4.0);
}
double cubic_pi(double u)
{
    return u * u * u * u / 4.0 - 7.0 * u * u * u / 3.0 + 7.0 * u * u - 8.0 * u;
}

// Toy 1-DOF backends (control inert -> advance() is a root find / descent).
struct OneDofBackend {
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
    void commit(fall_n::petsc::Unknowns, double) const {}
};

// Pi = (u^2-1)^2, R = 4u(u^2-1), K = 12u^2-4. The root u=0 is a maximum of Pi.
struct DoubleWellBackend : OneDofBackend {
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
    [[nodiscard]] double incremental_energy(fall_n::petsc::Unknowns u,
                                            fall_n::petsc::Unknowns uref) const
    {
        return well_pi(get1(u)) - well_pi(get1(uref));
    }
};

// The cubic (u-1)(u-2)(u-4), without and with analytic energy.
struct CubicBackend : OneDofBackend {
    void residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r) const
    {
        set1(r, cubic(get1(u)));
    }
    void K_T(fall_n::petsc::Unknowns u, Mat k) const
    {
        const double uu = get1(u);
        MatSetValue(k, 0, 0, 3.0 * uu * uu - 14.0 * uu + 14.0, INSERT_VALUES);
        MatAssemblyBegin(k, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(k, MAT_FINAL_ASSEMBLY);
    }
};
struct CubicEnergyBackend : CubicBackend {
    [[nodiscard]] double incremental_energy(fall_n::petsc::Unknowns u,
                                            fall_n::petsc::Unknowns uref) const
    {
        return cubic_pi(get1(u)) - cubic_pi(get1(uref));
    }
};

template <class Solver>
void seed(Solver& s, double value)
{
    Vec v = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 1, &v);
    set1(v, value);
    s.set_solution(fall_n::petsc::Unknowns{v});
    VecDestroy(&v);
}

fall_n::solve::RegularizedOptions base_options()
{
    fall_n::solve::RegularizedOptions cfg;
    cfg.max_iter = 200;
    cfg.atol = 1.0e-9;
    return cfg;
}

fall_n::solve::RegularizedOptions line_search_options()
{
    fall_n::solve::RegularizedOptions cfg = base_options();
    cfg.energy_search = true;
    return cfg;
}

} // namespace

TEST_CASE("plain LM from u0 = 0.15 lands on the maximum u = 0")
{
    fall_n::solve::RegularizedNewton<DoubleWellBackend> solver(DoubleWellBackend{}, base_options());
    seed(solver, 0.15);
    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", Pi = " << well_pi(u));
    CHECK(std::abs(u) < 1.0e-3);
    // ...and reports it as a converged root.
    CHECK(r.converged);
}

TEST_CASE("energy line search refuses the maximum")
{
    fall_n::solve::RegularizedNewton<DoubleWellBackend> solver(DoubleWellBackend{},
                                                               line_search_options());
    seed(solver, 0.15);
    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", Pi = " << well_pi(u) << ", converged = " << r.converged);
    CHECK(std::abs(u) > 0.05);
    // The energy never increased.
    CHECK(well_pi(u) <= well_pi(0.15) + 1.0e-12);
}

TEST_CASE("energy line search leaves descent inside a good basin unimpeded")
{
    fall_n::solve::RegularizedNewton<DoubleWellBackend> solver(DoubleWellBackend{},
                                                               line_search_options());
    seed(solver, 0.8);
    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", Pi = " << well_pi(u));
    // From u0 = 0.8 the solver converges to the minimum u = 1.
    CHECK((r.converged && std::abs(u - 1.0) < 1.0e-3));
}

TEST_CASE("energy line search leaves the cubic benchmark unaffected")
{
    fall_n::solve::RegularizedNewton<CubicEnergyBackend> solver(CubicEnergyBackend{},
                                                                line_search_options());
    seed(solver, 3.8);
    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", R = " << cubic(u));
    // From 3.8 the solver still lands on the energy-downhill root u = 4.
    CHECK((r.converged && std::abs(u - 4.0) < 1.0e-3));
}

TEST_CASE("with the gate off the energy backend is bit-identical to the plain backend")
{
    const auto cfg = base_options();
    fall_n::solve::RegularizedNewton<CubicBackend> plain(CubicBackend{}, cfg);
    fall_n::solve::RegularizedNewton<CubicEnergyBackend> ecap(CubicEnergyBackend{}, cfg);
    seed(plain, 3.8);
    seed(ecap, 3.8);
    plain.advance(0.0);
    ecap.advance(0.0);
    const double u1 = get1(plain.solution());
    const double u2 = get1(ecap.solution());
    CHECK(u1 == u2);
}

TEST_CASE("proximal continuation crosses the residual ridge to the minimum")
{
    // From u0 = 0.15 the residual |4u(u^2-1)| rises monotonically up to the ridge
    // at u = 1/sqrt(3): plain LM walks to the maximum u = 0 and the line search
    // alone refuses to move (every energy-downhill step raises |R|). The proximal
    // steps minimise Pi + kappa/2 (u-u_n)^2, whose convexified solution lies past
    // the ridge, and the kappa = 0 polish then converges to the true minimum u = 1.
    fall_n::solve::RegularizedOptions cfg_prox = base_options();
    cfg_prox.max_iter = 400;
    // kappa = frac*||diag K|| must exceed the largest negative curvature of the
    // potential (|Pi''(0)| = 4, with ||diag K(0.15)|| = 3.73) so that every proximal
    // subproblem is strictly convex (a single root) and the flow cannot jump
    // basins: frac = 2.
    cfg_prox.proximal = 2.0;
    fall_n::solve::RegularizedNewton<DoubleWellBackend> solver(DoubleWellBackend{}, cfg_prox);
    seed(solver, 0.15);
    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", Pi = " << well_pi(u));
    CHECK((r.converged && std::abs(u - 1.0) < 1.0e-4));
}

TEST_CASE("proximal continuation keeps the cubic benchmark intact")
{
    fall_n::solve::RegularizedOptions cfg_prox = base_options();
    cfg_prox.proximal = 0.5;
    fall_n::solve::RegularizedNewton<CubicEnergyBackend> solver(CubicEnergyBackend{}, cfg_prox);
    seed(solver, 3.5);
    const auto r = solver.advance(0.0);
    const double u = get1(solver.solution());
    INFO("u = " << u << ", R = " << cubic(u));
    // The connected basin from 3.5 still lands on u = 4.
    CHECK((r.converged && std::abs(u - 4.0) < 1.0e-3));
}
