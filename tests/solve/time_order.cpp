// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Order of accuracy in time of the default implicit integrator of DynamicAnalysis.
//
// The oscillator is one hexahedron with seven nodes held and one free degree of freedom
// (the x displacement of the far corner), so the assembled stiffness k and consistent
// mass m are 1 x 1 and the undamped free response is u(t) = u0 cos(w t), w^2 = k / m.
//
// DynamicAnalysis builds a PETSc TSALPHA2 integrator. With its default parameters
// (alpha_m = alpha_f = gamma = 1/2, beta = 1/4, spectral radius 1) the generalized-alpha
// method of Chung and Hulbert is the trapezoidal rule (average-acceleration Newmark).
// On a linear undamped oscillator that rule maps (sqrt(k) u, sqrt(m) v) by a rotation of
// angle theta = 2 atan(w dt / 2) per step, so the discrete solution is known exactly:
//   - the state error at time t in the energy norm is 2 |sin((w t - n theta) / 2)|,
//     second order in dt;
//   - the period grows by w dt / theta - 1 = (w dt)^2 / 12 + O(dt^4);
//   - the energy (m v^2 + k u^2) / 2 is conserved step by step.
//
// A second case starts the cube with its x = 0 face held (twelve free degrees of freedom)
// from its first discrete mode phi, found from the assembled K and M. The modes decouple, so
// the response is u0 phi cos(w_h t), and the trapezoidal rule gives u0 phi cos(n theta).
//
// References:
//   J. Chung, G. M. Hulbert, A time integration algorithm for structural dynamics with
//   improved numerical dissipation: the generalized-alpha method, J. Appl. Mech. 60
//   (1993) 371-375.
//   T. J. R. Hughes, The Finite Element Method, Dover (2000), sections 9.1-9.3.

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/petsc/vec.hh>

#include "check.hh"
#include "doctest.h"
#include "record.hh"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <petsc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <numbers>
#include <vector>

namespace {

constexpr char test_name[] = "solve.time_order";

// Unit cube, Poisson ratio zero, unit density. For the corner DOF k = 2E/9 and
// m = 1/27, so w^2 = 6E: E = 100 gives a period of 0.2565, about four periods in
// [0, 1], and the coarsest step dt = 2^-6 takes about 16 steps per period.
constexpr double young = 100.0;
constexpr double poisson = 0.0;
constexpr double density = 1.0;

constexpr std::size_t free_node = 7; // corner (1, 1, 1)
constexpr double amplitude = 1.0;    // initial displacement u0, zero initial velocity
constexpr double final_time = 1.0;

// Steps dt = 2^-6 ... 2^-9: every time level is a dyadic rational, so the step sums
// reach the final time exactly and no shortened last step is taken.
constexpr std::array<int, 4> step_exponents{6, 7, 8, 9};

// Lower bound on the observed order between consecutive steps (second-order scheme).
constexpr double order_floor = 1.9;

// The state error is a closed-form function of (w, dt, n) for the trapezoidal rule.
// The integrator reaches it up to the round-off of at most 512 steps of a direct solve
// (each step solves the linear stage equation in one Newton iteration with LU), far
// below the smallest error measured here (about 5e-3).
constexpr double prediction_tol = 1.0e-10;

// The period estimate from the three-term recurrence u(n+1) + u(n-1) = 2 cos(theta) u(n)
// is exact for a rotation; its error is round-off in a least-squares sum.
constexpr double period_tol = 1.0e-10;

// Energy drift: zero for the trapezoidal rule on a linear system; round-off grows at
// most linearly with the number of steps (512 at most) from a per-step error of a few
// ulp of the energy.
constexpr double energy_tol = 1.0e-12;

struct Oscillator {
    double stiffness{0.0};
    double mass{0.0};
    double omega{0.0};
};

struct Run {
    Oscillator system{};
    double time{0.0};
    PetscInt steps{0};
    double displacement{0.0};
    double velocity{0.0};
    std::vector<double> history{};  // u at every time level, initial state included
    double energy_drift{0.0};       // max |E_n / E_0 - 1|
    std::array<double, 4> params{}; // alpha_m, alpha_f, gamma, beta
    bool alpha2{false};
    bool fixed_step{false};
};

void build_cube(fall_n::Domain<3>& domain)
{
    domain.reserve_nodes(8);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        conn.data());
    domain.build();
}

double first_entry(Vec v)
{
    const PetscScalar* values = nullptr;
    VecGetArrayRead(v, &values);
    const double out = static_cast<double>(values[0]);
    VecRestoreArrayRead(v, &values);
    return out;
}

double first_entry(Mat a)
{
    PetscInt row = 0;
    PetscScalar value = 0.0;
    MatGetValues(a, 1, &row, 1, &row, &value);
    return static_cast<double>(value);
}

// Integrates the free vibration with step dt up to final_time.
Run integrate(double dt)
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<3> domain;
    build_cube(domain);
    fall_n::mat::LinearElastic3D site{young, poisson};
    fall_n::Material<Space> material{site};
    fall_n::Model<fall_n::elem::Continuum<Space>> model{domain, material};
    for (std::size_t id = 0; id < 8; ++id) {
        if (id != free_node)
            model.fix(id);
    }
    model.prescribe(free_node, 1);
    model.prescribe(free_node, 2);
    model.setup();
    model.set_density(density);

    Run run;

    // Stiffness of the single free DOF, assembled as the analysis assembles K0.
    fall_n::petsc::OwnedMat stiffness;
    FALL_N_PETSC_CHECK(DMCreateMatrix(model.dm(), stiffness.ptr()));
    FALL_N_PETSC_CHECK(MatSetOption(stiffness, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    FALL_N_PETSC_CHECK(MatZeroEntries(stiffness));
    model.assemble_K(stiffness);

    fall_n::DynamicAnalysis analysis(model);
    fall_n::bc::Pattern<3> conditions;
    conditions.add_initial_condition({free_node, {amplitude, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    analysis.set_initial_conditions(conditions);
    analysis.setup();

    PetscInt size = 0;
    VecGetSize(analysis.solution(), &size);
    REQUIRE(size == 1);

    run.system.stiffness = first_entry(stiffness);
    run.system.mass = first_entry(analysis.mass_matrix());
    REQUIRE(run.system.stiffness > 0.0);
    REQUIRE(run.system.mass > 0.0);
    run.system.omega = std::sqrt(run.system.stiffness / run.system.mass);

    TS ts = analysis.ts();
    TSType type = nullptr;
    TSGetType(ts, &type);
    run.alpha2 = type != nullptr && std::strcmp(type, TSALPHA2) == 0;
    REQUIRE(run.alpha2);
    TSAlpha2GetParams(ts, &run.params[0], &run.params[1], &run.params[2], &run.params[3]);

    const double k = run.system.stiffness;
    const double m = run.system.mass;
    const double initial_energy = 0.5 * k * amplitude * amplitude;
    analysis.set_monitor(
        [&](PetscInt, double, fall_n::petsc::Unknowns U, fall_n::petsc::Unknowns V) {
            const double u = first_entry(U);
            const double v = first_entry(V);
            run.history.push_back(u);
            const double energy = 0.5 * (m * v * v + k * u * u);
            run.energy_drift = std::max(run.energy_drift, std::abs(energy / initial_energy - 1.0));
        });

    REQUIRE(analysis.solve({.end = final_time, .dt = dt}));

    Vec U = nullptr;
    Vec V = nullptr;
    TS2GetSolution(ts, &U, &V);
    run.displacement = first_entry(U);
    run.velocity = first_entry(V);
    run.time = analysis.time();
    run.steps = analysis.num_steps();

    TSAdapt adapt = nullptr;
    TSAdaptType adapt_type = nullptr;
    TSGetAdapt(ts, &adapt);
    TSAdaptGetType(adapt, &adapt_type);
    run.fixed_step = adapt_type != nullptr && std::strcmp(adapt_type, TSADAPTNONE) == 0;
    return run;
}

// Error of the final state in the energy norm, relative to the initial energy norm.
double state_error(const Run& run)
{
    const double w = run.system.omega;
    const double u_exact = amplitude * std::cos(w * run.time);
    const double v_exact = -amplitude * w * std::sin(w * run.time);
    const double du = run.displacement - u_exact;
    const double dv = run.velocity - v_exact;
    return std::sqrt(run.system.stiffness * du * du + run.system.mass * dv * dv) /
           (std::sqrt(run.system.stiffness) * amplitude);
}

// Rotation angle per step of the trapezoidal rule.
double trapezoidal_angle(double omega, double dt)
{
    return 2.0 * std::atan(0.5 * omega * dt);
}

// Angle per step fitted to u(n+1) + u(n-1) = 2 cos(theta) u(n) by least squares.
double fitted_angle(const std::vector<double>& u)
{
    double num = 0.0;
    double den = 0.0;
    for (std::size_t n = 1; n + 1 < u.size(); ++n) {
        num += u[n] * (u[n + 1] + u[n - 1]);
        den += 2.0 * u[n] * u[n];
    }
    return std::acos(num / den);
}

double step_size(std::size_t i)
{
    return std::ldexp(1.0, -step_exponents[i]);
}

// The four integrations, computed once and shared by the subcases.
const std::vector<Run>& all_runs()
{
    static const std::vector<Run> runs = [] {
        std::vector<Run> out;
        for (std::size_t i = 0; i < step_exponents.size(); ++i) {
            out.push_back(integrate(step_size(i)));
        }
        return out;
    }();
    return runs;
}

} // namespace

TEST_CASE("the default integrator is the trapezoidal rule and is second order in dt")
{
    const std::vector<Run>& runs = all_runs();
    REQUIRE(runs.size() == step_exponents.size());
    std::vector<double> steps;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        steps.push_back(step_size(i));
    }

    const Run& first = runs.front();

    SUBCASE("default TSALPHA2 parameters give the trapezoidal rule")
    {
        MESSAGE("k = " << first.system.stiffness << ", m = " << first.system.mass
                       << ", omega = " << first.system.omega
                       << ", period = " << 2.0 * std::numbers::pi / first.system.omega);
        // Chung and Hulbert with spectral radius 1: alpha_m = alpha_f = gamma = 1/2,
        // beta = 1/4. Any other value changes the scheme, so the comparison is exact.
        constexpr std::array<double, 4> expected{0.5, 0.5, 0.5, 0.25};
        constexpr std::array<const char*, 4> names{
            "TSALPHA2 default alpha_m", "TSALPHA2 default alpha_f", "TSALPHA2 default gamma",
            "TSALPHA2 default beta"};
        for (std::size_t i = 0; i < 4; ++i) {
            INFO(names[i] << " = " << first.params[i]);
            CHECK(first.params[i] == expected[i]);
            fall_n::test::record({test_name, names[i], first.params[i], expected[i], 0.0,
                                  "Chung and Hulbert (1993), spectral radius 1"});
        }
        for (const Run& run : runs) {
            CHECK(run.fixed_step);
        }
    }

    SUBCASE("every run takes exactly final_time / dt steps")
    {
        for (std::size_t i = 0; i < runs.size(); ++i) {
            const auto expected = static_cast<PetscInt>(std::lround(final_time / steps[i]));
            INFO("dt = " << steps[i] << ": " << runs[i].steps << " steps, t = " << runs[i].time);
            CHECK(runs[i].steps == expected);
            CHECK(runs[i].time == final_time);
            CHECK(runs[i].history.size() == static_cast<std::size_t>(expected) + 1);
        }
    }

    SUBCASE("the final-state error matches the trapezoidal rule and is second order")
    {
        std::vector<double> errors;
        for (std::size_t i = 0; i < runs.size(); ++i) {
            const Run& run = runs[i];
            const double error = state_error(run);
            const double angle = trapezoidal_angle(run.system.omega, steps[i]);
            // Angle lag of the discrete rotation behind the exact one at t = 1.
            const double lag = run.system.omega * run.time - static_cast<double>(run.steps) * angle;
            const double predicted = 2.0 * std::abs(std::sin(0.5 * lag));
            errors.push_back(error);
            MESSAGE("dt = 2^-" << step_exponents[i] << ", w dt = " << run.system.omega * steps[i]
                               << ": error " << error << ", predicted " << predicted
                               << ", difference " << error - predicted);
            CHECK(std::abs(error - predicted) <= prediction_tol);
            fall_n::test::record(
                {test_name,
                 std::format("energy-norm state error at t = 1, dt = 2^-{}", step_exponents[i]),
                 error, predicted, prediction_tol,
                 "exact discrete solution of the trapezoidal rule"});
        }
        for (std::size_t i = 0; i + 1 < errors.size(); ++i) {
            const double order = fall_n::test::observed_order(errors[i], errors[i + 1], 2.0);
            MESSAGE("observed order between dt = 2^-" << step_exponents[i] << " and 2^-"
                                                      << step_exponents[i + 1] << ": " << order);
            CHECK(order >= order_floor);
            fall_n::test::record({test_name,
                                  std::format("observed order in dt, 2^-{} to 2^-{}",
                                              step_exponents[i], step_exponents[i + 1]),
                                  order, 2.0, 2.0 - order_floor,
                                  "second-order scheme, Chung and Hulbert (1993)"});
        }
    }

    SUBCASE("the period error is that of the trapezoidal rule")
    {
        for (std::size_t i = 0; i < runs.size(); ++i) {
            const Run& run = runs[i];
            const double wdt = run.system.omega * steps[i];
            const double observed = wdt / fitted_angle(run.history) - 1.0;
            const double exact = wdt / trapezoidal_angle(run.system.omega, steps[i]) - 1.0;
            const double leading = wdt * wdt / 12.0;
            MESSAGE("dt = 2^-" << step_exponents[i] << ": period elongation " << observed
                               << ", exact " << exact << ", difference " << observed - exact
                               << ", leading term (w dt)^2 / 12 = " << leading);
            CHECK(std::abs(observed - exact) <= period_tol);
            fall_n::test::record(
                {test_name,
                 std::format("relative period elongation, dt = 2^-{}", step_exponents[i]), observed,
                 exact, period_tol, "Hughes (2000) section 9.3, trapezoidal rule"});
        }
    }

    SUBCASE("the energy is conserved over four periods")
    {
        for (std::size_t i = 0; i < runs.size(); ++i) {
            MESSAGE("dt = 2^-" << step_exponents[i]
                               << ": max |E/E0 - 1| = " << runs[i].energy_drift);
            CHECK(runs[i].energy_drift <= energy_tol);
            fall_n::test::record({test_name,
                                  std::format("max relative energy drift over t in [0, 1], "
                                              "dt = 2^-{}",
                                              step_exponents[i]),
                                  runs[i].energy_drift, 0.0, energy_tol,
                                  "trapezoidal rule conserves energy, Hughes (2000) 9.3"});
        }
    }
}

namespace {

// Clamped cube for the modal case: E = 1000, Poisson ratio zero, unit density.
constexpr double modal_young = 1000.0;
constexpr double modal_amplitude = 1.0e-3; // largest initial displacement [L]
constexpr std::size_t modal_dofs = 12;     // four free nodes, three components each

// 200 steps per period over 1.5 periods. The trapezoidal rule lags the exact phase by
// n theta - w t = w t (w dt)^2 / 12 + O(dt^4), 7.8e-4 rad at the end, so the gap to
// u0 phi cos(w_h t) stays below 1e-3 u0.
constexpr int steps_per_period = 200;
constexpr double modal_periods = 1.5;
constexpr double modal_continuous_tol = 1.0e-3;

// The discrete solution u0 phi cos(n theta) holds up to the round-off of the eigenvector
// and of 300 linear solves (largest measured gap 2.4e-14 u0).
constexpr double modal_discrete_tol = 1.0e-12;

Eigen::MatrixXd dense(Mat a, PetscInt n)
{
    std::vector<PetscInt> rows(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i)
        rows[static_cast<std::size_t>(i)] = i;
    std::vector<PetscScalar> values(static_cast<std::size_t>(n * n));
    FALL_N_PETSC_CHECK(MatGetValues(a, n, rows.data(), n, rows.data(), values.data()));
    Eigen::MatrixXd out(n, n);
    for (PetscInt i = 0; i < n; ++i) {
        for (PetscInt j = 0; j < n; ++j) {
            out(i, j) = static_cast<double>(values[static_cast<std::size_t>(i * n + j)]);
        }
    }
    return out;
}

Eigen::VectorXd to_vector(Vec v)
{
    PetscInt n = 0;
    VecGetSize(v, &n);
    const PetscScalar* values = nullptr;
    VecGetArrayRead(v, &values);
    Eigen::VectorXd out(n);
    for (PetscInt i = 0; i < n; ++i)
        out(i) = static_cast<double>(values[i]);
    VecRestoreArrayRead(v, &values);
    return out;
}

} // namespace

TEST_CASE("free vibration from the first discrete mode follows u0 cos(w_h t)")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<3> domain;
    build_cube(domain);
    fall_n::mat::LinearElastic3D site{modal_young, 0.0};
    fall_n::Material<Space> material{site};
    fall_n::Model<fall_n::elem::Continuum<Space>> model{domain, material};
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    model.set_density(density);

    fall_n::petsc::OwnedMat stiffness;
    FALL_N_PETSC_CHECK(DMCreateMatrix(model.dm(), stiffness.ptr()));
    FALL_N_PETSC_CHECK(MatSetOption(stiffness, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    FALL_N_PETSC_CHECK(MatZeroEntries(stiffness));
    model.assemble_K(stiffness);
    fall_n::petsc::OwnedMat mass;
    FALL_N_PETSC_CHECK(DMCreateMatrix(model.dm(), mass.ptr()));
    FALL_N_PETSC_CHECK(MatSetOption(mass, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    model.assemble_M(mass);

    fall_n::petsc::OwnedUnknowns initial;
    FALL_N_PETSC_CHECK(DMCreateGlobalVector(model.dm(), initial.ptr()));
    PetscInt n = 0;
    VecGetSize(initial, &n);
    REQUIRE(n == static_cast<PetscInt>(modal_dofs));

    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> modes(dense(stiffness, n),
                                                                    dense(mass, n));
    REQUIRE(modes.info() == Eigen::Success);
    const double omega = std::sqrt(modes.eigenvalues()(0));
    Eigen::VectorXd phi = modes.eigenvectors().col(0);
    phi *= modal_amplitude / phi.cwiseAbs().maxCoeff();
    for (PetscInt i = 0; i < n; ++i) {
        FALL_N_PETSC_CHECK(VecSetValue(initial, i, phi(i), INSERT_VALUES));
    }
    FALL_N_PETSC_CHECK(VecAssemblyBegin(initial));
    FALL_N_PETSC_CHECK(VecAssemblyEnd(initial));

    const double period = 2.0 * std::numbers::pi / omega;
    const double dt = period / steps_per_period;
    const double theta = trapezoidal_angle(omega, dt);

    fall_n::DynamicAnalysis analysis(model);
    analysis.set_initial_displacement(initial);
    double continuous_gap = 0.0;
    double discrete_gap = 0.0;
    PetscInt last_step = 0;
    analysis.set_monitor([&](PetscInt step, double t, fall_n::petsc::Unknowns U,
                             fall_n::petsc::Unknowns) {
        const Eigen::VectorXd u = to_vector(U);
        continuous_gap =
            std::max(continuous_gap, (u - phi * std::cos(omega * t)).cwiseAbs().maxCoeff());
        discrete_gap =
            std::max(discrete_gap,
                     (u - phi * std::cos(static_cast<double>(step) * theta)).cwiseAbs().maxCoeff());
        last_step = step;
    });
    REQUIRE(analysis.solve({.end = modal_periods * period, .dt = dt}));

    continuous_gap /= modal_amplitude;
    discrete_gap /= modal_amplitude;
    MESSAGE("first discrete mode: w_h = "
            << omega << " rad/s, period " << period << " s, " << last_step
            << " steps; largest gap to u0 phi cos(w_h t) " << continuous_gap
            << " u0, to u0 phi cos(n theta) " << discrete_gap << " u0");
    CHECK(last_step >= static_cast<PetscInt>(modal_periods * steps_per_period));
    CHECK(continuous_gap <= modal_continuous_tol);
    CHECK(discrete_gap <= modal_discrete_tol);
    fall_n::test::record({test_name, "first-mode free vibration, max |u - u0 phi cos(w_h t)| / u0",
                          continuous_gap, 0.0, modal_continuous_tol,
                          "semi-discrete modal solution"});
    fall_n::test::record(
        {test_name, "first-mode free vibration, max |u - u0 phi cos(n theta)| / u0", discrete_gap,
         0.0, modal_discrete_tol, "exact discrete solution of the trapezoidal rule"});
}
