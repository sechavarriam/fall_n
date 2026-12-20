// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the PETSc bordered mixed-control adapter on an elastic NonlinearAnalysis load step.

#include <fall_n/solve/bordered/linearize.hh>

#include <array>
#include <cmath>

#include "doctest.h"

#include <fall_n/solve/Control.hh>
#include <fall_n/Domain.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/Model.hh>
#include <fall_n/gauss/Legendre.hh>

namespace {

static constexpr std::size_t dim = 3;
using Policy = fall_n::mat::Solid3D;

void create_unit_cube(fall_n::Domain<dim>& domain)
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

} // namespace

TEST_CASE("fixed-control bordered adapter closes an elastic load step")
{
    fall_n::Domain<dim> domain;
    create_unit_cube(domain);

    fall_n::Material<Policy> material{fall_n::mat::ElasticMaterial3D{200.0, 0.30},
                                      fall_n::mat::ElasticUpdate{}};
    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> model{domain,
                                                                                   material};
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();

    for (const std::size_t node_id : {1ul, 3ul, 5ul, 7ul}) {
        model.add_load(node_id, 0.25, 0.0, 0.0);
    }

    fall_n::NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = 1, .max_bisections = 0}, fall_n::solve::LoadControl{});

    auto initial = analysis.copy_solution();
    const auto result = fall_n::solve::bordered::newton(
        fall_n::solve::bordered::State{.u = initial.get(), .lambda = 1.0},
        [&](const fall_n::solve::bordered::State& state) {
            return fall_n::solve::bordered::linearize(
                analysis, state, 1.0, fall_n::solve::bordered::FdOptions{.h = 1.0e-7});
        },
        fall_n::solve::bordered::NewtonOptions{.max_iter = 8,
                                               .atol = 1.0e-8,
                                               .constraint_atol = 1.0e-12,
                                               .line_search_enabled = false});

    REQUIRE(result.is_converged());
    // The fixed-control constraint keeps the target load parameter.
    CHECK(std::abs(result.lambda - 1.0) < 1.0e-12);

    // The residual is small at the accepted state.
    auto residual_check = fall_n::solve::bordered::linearize(
        analysis, fall_n::solve::bordered::State{.u = result.u.get(), .lambda = result.lambda},
        1.0);
    PetscReal residual_norm = 0.0;
    VecNorm(residual_check.residual.get(), NORM_2, &residual_norm);
    CHECK(residual_norm < 1.0e-8);

    // The accepted state synchronizes back to the model and advances the clock.
    analysis.apply_control(result.lambda);
    analysis.accept(result.u.get(), result.lambda,
                    decltype(analysis)::StepReport{
                        .num_iter = result.num_iter,
                        .last = {.residual_norm = result.residual_norm,
                                 .profile = {.label = "bordered-fixed-control-test"}}});
    PetscReal model_state_norm = 0.0;
    VecNorm(model.displacement(), NORM_2, &model_state_norm);
    CHECK(model_state_norm > 1.0e-12);
    CHECK(std::abs(analysis.time() - 1.0) < 1.0e-12);
}

TEST_CASE("arc-length bordered adapter evaluates the sphere about its center")
{
    // a null center at λ = 0, a zero radius and load weight, and no shift of K_T
    const fall_n::solve::bordered::ArcSphere defaults{};
    CHECK(defaults.center.u == nullptr);
    CHECK(defaults.center.lambda == 0.0);
    CHECK(defaults.radius == 0.0);
    CHECK(defaults.load_scaling == 0.0);
    CHECK(defaults.shift == 0.0);

    fall_n::Domain<dim> domain;
    create_unit_cube(domain);

    fall_n::Material<Policy> material{fall_n::mat::ElasticMaterial3D{200.0, 0.30},
                                      fall_n::mat::ElasticUpdate{}};
    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> model{domain,
                                                                                   material};
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();

    for (const std::size_t node_id : {1ul, 3ul, 5ul, 7ul}) {
        model.add_load(node_id, 0.25, 0.0, 0.0);
    }

    fall_n::NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = 1, .max_bisections = 0}, fall_n::solve::LoadControl{});

    // center u₀ = 0, point u = 10⁻³ in every free unknown
    auto center = analysis.copy_solution();
    auto point = analysis.copy_solution();
    VecSet(point.get(), 1.0e-3);
    PetscInt n = 0;
    VecGetSize(point.get(), &n);
    REQUIRE(n > 0);

    const double psi = 2.0;
    const double radius = 0.05;
    const double lambda0 = 0.25;
    const double lambda = 0.5;
    fall_n::solve::bordered::ArcSphere sphere{
        .center = {.u = center.get(), .lambda = lambda0}, .radius = radius, .load_scaling = psi};
    const fall_n::solve::bordered::State state{.u = point.get(), .lambda = lambda};
    const auto plain = fall_n::solve::bordered::linearize(analysis, state, sphere);

    // c = ‖u − u₀‖₂² + ψ² (λ − λ₀)² − Δs², ∂c/∂u = 2 (u − u₀), ∂c/∂λ = 2 ψ² (λ − λ₀)
    const double du2 = static_cast<double>(n) * 1.0e-6;
    const double dl = lambda - lambda0;
    CHECK(plain.constraint ==
          doctest::Approx(du2 + psi * psi * dl * dl - radius * radius).epsilon(1.0e-12));
    CHECK(plain.dc_dlambda == doctest::Approx(2.0 * psi * psi * dl).epsilon(1.0e-14));
    PetscReal row_norm = 0.0;
    VecNorm(plain.dc_du.get(), NORM_2, &row_norm);
    CHECK(row_norm == doctest::Approx(2.0e-3 * std::sqrt(static_cast<double>(n))).epsilon(1.0e-12));

    // the shift adds shift·‖diag K_T‖₂ to every diagonal entry of K_T
    sphere.shift = 0.1;
    const auto shifted = fall_n::solve::bordered::linearize(analysis, state, sphere);
    auto diagonal = analysis.make_vector();
    auto shifted_diagonal = analysis.make_vector();
    MatGetDiagonal(plain.K_T.get(), diagonal.get());
    MatGetDiagonal(shifted.K_T.get(), shifted_diagonal.get());
    PetscReal diagonal_norm = 0.0;
    VecNorm(diagonal.get(), NORM_2, &diagonal_norm);
    VecAXPY(shifted_diagonal.get(), -1.0, diagonal.get());
    PetscReal smallest = 0.0;
    PetscReal largest = 0.0;
    VecMin(shifted_diagonal.get(), nullptr, &smallest);
    VecMax(shifted_diagonal.get(), nullptr, &largest);
    CHECK(smallest == doctest::Approx(0.1 * diagonal_norm).epsilon(1.0e-12));
    CHECK(largest == doctest::Approx(0.1 * diagonal_norm).epsilon(1.0e-12));
}
