// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the PETSc bordered mixed-control Newton kernel: displacement, load and arc-length constraints.

#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/bordered/newton.hh>

#include "doctest.h"

#include <cmath>
#include <vector>

// Passes when |a - b| <= tol.
#define CHECK_WITHIN(a, b, tol)                                                                    \
    do {                                                                                           \
        const double within_a_ = (a);                                                              \
        const double within_b_ = (b);                                                              \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol));          \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                                           \
    } while (false)

namespace {

fall_n::petsc::OwnedUnknowns make_seq_vec(std::vector<double> values)
{
    fall_n::petsc::OwnedUnknowns v;
    VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(values.size()), v.ptr());
    for (PetscInt i = 0; i < static_cast<PetscInt>(values.size()); ++i) {
        VecSetValue(v.get(), i, values[static_cast<std::size_t>(i)], INSERT_VALUES);
    }
    VecAssemblyBegin(v.get());
    VecAssemblyEnd(v.get());
    return v;
}

fall_n::petsc::OwnedMat make_seq_mat(PetscInt rows, PetscInt cols)
{
    fall_n::petsc::OwnedMat m;
    MatCreateSeqAIJ(PETSC_COMM_SELF, rows, cols, cols, nullptr, m.ptr());
    MatSetOption(m.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
    return m;
}

double value_at(Vec v, PetscInt i)
{
    PetscScalar value = 0.0;
    VecGetValues(v, 1, &i, &value);
    return static_cast<double>(value);
}

// R = 10 u - lambda with the displacement constraint u = 2.
fall_n::solve::bordered::System make_linear_eval(const fall_n::solve::bordered::State& state)
{
    const double u = value_at(state.u, 0);
    const double lambda = state.lambda;
    fall_n::solve::bordered::System e;
    e.residual = make_seq_vec({10.0 * u - lambda});
    e.K_T = make_seq_mat(1, 1);
    MatSetValue(e.K_T.get(), 0, 0, 10.0, INSERT_VALUES);
    MatAssemblyBegin(e.K_T.get(), MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(e.K_T.get(), MAT_FINAL_ASSEMBLY);
    e.dr_dlambda = make_seq_vec({-1.0});
    e.dc_du = make_seq_vec({1.0});
    e.constraint = u - 2.0;
    e.dc_dlambda = 0.0;
    return e;
}

// R = u^2 - lambda with the displacement constraint u = 3.
fall_n::solve::bordered::System make_nonlinear_eval(const fall_n::solve::bordered::State& state)
{
    const double u = value_at(state.u, 0);
    const double lambda = state.lambda;
    fall_n::solve::bordered::System e;
    e.residual = make_seq_vec({u * u - lambda});
    e.K_T = make_seq_mat(1, 1);
    MatSetValue(e.K_T.get(), 0, 0, 2.0 * u, INSERT_VALUES);
    MatAssemblyBegin(e.K_T.get(), MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(e.K_T.get(), MAT_FINAL_ASSEMBLY);
    e.dr_dlambda = make_seq_vec({-1.0});
    e.dc_du = make_seq_vec({1.0});
    e.constraint = u - 3.0;
    e.dc_dlambda = 0.0;
    return e;
}

// R = u^2 - lambda with the load held at lambda = 1.
fall_n::solve::bordered::System make_fixed_lambda(const fall_n::solve::bordered::State& state)
{
    const double u = value_at(state.u, 0);
    const double lambda = state.lambda;
    fall_n::solve::bordered::System e;
    e.residual = make_seq_vec({u * u - lambda});
    e.K_T = make_seq_mat(1, 1);
    MatSetValue(e.K_T.get(), 0, 0, 2.0 * u, INSERT_VALUES);
    MatAssemblyBegin(e.K_T.get(), MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(e.K_T.get(), MAT_FINAL_ASSEMBLY);
    e.dr_dlambda = make_seq_vec({-1.0});
    e.dc_du = make_seq_vec({0.0});
    e.constraint = lambda - 1.0;
    e.dc_dlambda = 1.0;
    return e;
}

// Toy equilibrium R(u, lambda) = u^2 - lambda, the parabola lambda = u^2.
// Under load control the tangent K = 2u vanishes at the fold (u = 0, lambda = 0)
// and Newton on lambda cannot cross it. A spherical (Crisfield) arc-length
// continuation traces the whole parabola from u = +1 through u = 0 to u = -1.
// This isolates the bordered algebra, the arc-length constraint and the secant
// predictor across a singular tangent from any finite element assembly.
fall_n::solve::bordered::System make_parabola_arc(const fall_n::solve::bordered::State& state,
                                                  double u_ref,
                                                  double lambda_ref,
                                                  double ds,
                                                  double psi)
{
    const double u = value_at(state.u, 0);
    const double lambda = state.lambda;
    fall_n::solve::bordered::System e;
    e.residual = make_seq_vec({u * u - lambda});
    e.K_T = make_seq_mat(1, 1);
    MatSetValue(e.K_T.get(), 0, 0, 2.0 * u, INSERT_VALUES); // K = 2u -> 0
    MatAssemblyBegin(e.K_T.get(), MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(e.K_T.get(), MAT_FINAL_ASSEMBLY);
    e.dr_dlambda = make_seq_vec({-1.0}); // dR/dlambda = -1
    const double du = u - u_ref;
    const double dl = lambda - lambda_ref;
    e.dc_du = make_seq_vec({2.0 * du});                     // dc/du = 2 du
    e.constraint = du * du + psi * psi * dl * dl - ds * ds; // spherical
    e.dc_dlambda = 2.0 * psi * psi * dl;                    // dc/dlambda
    return e;
}

void check_limit_point(bool with_regularization)
{
    const double ds = 0.1;
    const double psi = 1.0;            // spherical
    double u_cur = 1.0, lam_cur = 1.0; // on the path: 1^2 = 1
    double u_prev = 1.0, lam_prev = 1.0;
    bool have_prev = false;

    double u_min = u_cur, u_max = u_cur, max_residual = 0.0;
    bool crossed_fold = false; // saw a converged point with |K|=|2u| < 0.2
    int accepted = 0;

    for (int step = 0; step < 200 && u_cur > -1.0; ++step) {
        double u_pred = 0.0, lam_pred = 0.0;
        if (have_prev) { // secant predictor
            const double du = u_cur - u_prev;
            const double dl = lam_cur - lam_prev;
            const double nrm = std::sqrt(du * du + psi * psi * dl * dl);
            const double sc = nrm > 1.0e-14 ? ds / nrm : 0.0;
            u_pred = u_cur + sc * du;
            lam_pred = lam_cur + sc * dl;
        } else { // first step: nudge toward decreasing u (toward the fold)
            u_pred = u_cur - ds;
            lam_pred = lam_cur;
        }
        const double u_ref = u_cur, lam_ref = lam_cur;
        auto u_pred_vec = make_seq_vec({u_pred});

        const auto res = fall_n::solve::bordered::newton(
            fall_n::solve::bordered::State{.u = u_pred_vec, .lambda = lam_pred},
            [&](const fall_n::solve::bordered::State& st) {
                return make_parabola_arc(st, u_ref, lam_ref, ds, psi);
            },
            [&] {
                fall_n::solve::bordered::NewtonOptions s;
                s.max_iter = 40;
                s.atol = 1.0e-10;
                s.constraint_atol = 1.0e-10;
                s.line_search_enabled = true;
                s.max_cuts = 20;
                if (with_regularization) {
                    s.start = 1.0e-3; // exercises the kernel's LM regularization
                    s.cap = 1.0e-1;
                }
                return s;
            }());

        if (!res.is_converged()) {
            MESSAGE("arc step " << step << " did not converge near u=" << u_cur << " (status "
                                << static_cast<int>(res.status) << ")");
            break;
        }
        u_prev = u_cur;
        lam_prev = lam_cur;
        u_cur = value_at(res.u.get(), 0);
        lam_cur = res.lambda;
        // residual of the accepted point on the true path (should be ~0)
        max_residual = std::max(max_residual, std::abs(u_cur * u_cur - lam_cur));
        u_min = std::min(u_min, u_cur);
        u_max = std::max(u_max, u_cur);
        if (std::abs(2.0 * u_cur) < 0.2)
            crossed_fold = true;
        ++accepted;
    }

    // The continuation advances many steps along the parabola.
    CHECK(accepted >= 15);
    // A converged point lands in the singular-tangent zone (u ~ 0).
    CHECK(crossed_fold);
    // The path crosses the load limit point: u goes from +1 past 0 to below -0.5.
    CHECK(u_min < -0.5);
    // Every accepted point stays on the true equilibrium path.
    CHECK(max_residual < 1.0e-6);
}

} // namespace

TEST_CASE("bordered Newton enforces a linear displacement constraint")
{
    auto u0 = make_seq_vec({0.0});
    const auto result = fall_n::solve::bordered::newton(
        fall_n::solve::bordered::State{.u = u0, .lambda = 0.0}, make_linear_eval,
        fall_n::solve::bordered::NewtonOptions{.atol = 1.0e-12, .constraint_atol = 1.0e-12});

    REQUIRE(result.is_converged());
    // The displacement constraint holds and the load parameter is recovered.
    CHECK_WITHIN(value_at(result.u.get(), 0), 2.0, 1.0e-12);
    CHECK_WITHIN(result.lambda, 20.0, 1.0e-12);
    CHECK(result.num_allocations == 4);
    CHECK(result.num_evals >= result.num_iter);
}

TEST_CASE("fixed-control residual line search damps a bad Newton step")
{
    auto u0 = make_seq_vec({0.1});
    const auto result = fall_n::solve::bordered::newton(
        fall_n::solve::bordered::State{.u = u0, .lambda = 1.0}, make_fixed_lambda,
        fall_n::solve::bordered::NewtonOptions{.max_iter = 20,
                                               .atol = 1.0e-12,
                                               .constraint_atol = 1.0e-12,
                                               .line_search_enabled = true,
                                               .max_cuts = 16,
                                               .merit = fall_n::solve::bordered::Merit::residual});

    REQUIRE(result.is_converged());
    // The line search closes the residual and keeps lambda fixed.
    CHECK_WITHIN(value_at(result.u.get(), 0), 1.0, 1.0e-10);
    CHECK_WITHIN(result.lambda, 1.0, 1.0e-12);
    CHECK(result.num_allocations == 4);
    CHECK(result.num_evals > result.num_iter);
}

TEST_CASE("bordered Newton closes a nonlinear constraint problem")
{
    auto u0 = make_seq_vec({1.0});
    const auto result = fall_n::solve::bordered::newton(
        fall_n::solve::bordered::State{.u = u0, .lambda = 1.0}, make_nonlinear_eval,
        fall_n::solve::bordered::NewtonOptions{
            .atol = 1.0e-12, .constraint_atol = 1.0e-12, .line_search_enabled = true});

    REQUIRE(result.is_converged());
    CHECK_WITHIN(value_at(result.u.get(), 0), 3.0, 1.0e-12);
    CHECK_WITHIN(result.lambda, 9.0, 1.0e-10);
}

TEST_CASE("invalid evaluation is rejected")
{
    // The evaluation returns one-entry vectors while the state has two unknowns.
    auto u0 = make_seq_vec({0.0, 0.0});
    auto invalid = [](const fall_n::solve::bordered::State&) {
        fall_n::solve::bordered::System e;
        e.residual = make_seq_vec({0.0});
        e.K_T = make_seq_mat(1, 1);
        MatSetValue(e.K_T.get(), 0, 0, 1.0, INSERT_VALUES);
        MatAssemblyBegin(e.K_T.get(), MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(e.K_T.get(), MAT_FINAL_ASSEMBLY);
        e.dr_dlambda = make_seq_vec({1.0});
        e.dc_du = make_seq_vec({1.0});
        return e;
    };

    const auto result = fall_n::solve::bordered::newton(
        fall_n::solve::bordered::State{.u = u0, .lambda = 0.0}, invalid);
    CHECK(result.status == fall_n::solve::bordered::NewtonStatus::invalid_input);
}

TEST_CASE("arc length traces through a limit point")
{
    check_limit_point(false);
}

TEST_CASE("arc length with kernel regularization traces through a limit point")
{
    check_limit_point(true);
}

TEST_CASE("bordered line search requires a sufficient decrease of the merit")
{
    // R = atan(u) - lambda under the fixed control c = lambda, from u = 1.35.
    // The full step keeps 95 % of the merit and is cut back to the half step.
    auto evaluator = [](const fall_n::solve::bordered::State& state) {
        const double u = value_at(state.u, 0);
        const double lambda = state.lambda;
        fall_n::solve::bordered::System e;
        e.residual = make_seq_vec({std::atan(u) - lambda});
        e.K_T = make_seq_mat(1, 1);
        MatSetValue(e.K_T.get(), 0, 0, 1.0 / (1.0 + u * u), INSERT_VALUES);
        MatAssemblyBegin(e.K_T.get(), MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(e.K_T.get(), MAT_FINAL_ASSEMBLY);
        e.dr_dlambda = make_seq_vec({-1.0});
        e.dc_du = make_seq_vec({0.0});
        e.constraint = lambda;
        e.dc_dlambda = 1.0;
        return e;
    };

    auto u0 = make_seq_vec({1.35});
    const auto result = fall_n::solve::bordered::newton(
        fall_n::solve::bordered::State{.u = u0, .lambda = 0.0}, evaluator,
        fall_n::solve::bordered::NewtonOptions{.atol = 1.0e-12,
                                               .constraint_atol = 1.0e-12,
                                               .line_search_enabled = true,
                                               .armijo = 0.25});

    REQUIRE(result.is_converged());
    REQUIRE_FALSE(result.history.empty());
    CHECK_WITHIN(result.history.front().alpha, 0.5, 1.0e-12);
    CHECK(result.num_iter == 3);
    CHECK_WITHIN(value_at(result.u.get(), 0), 0.0, 1.0e-12);
}
