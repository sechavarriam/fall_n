// Tests the PETSc bordered mixed-control adapter on an elastic NonlinearAnalysis load step.

#include "src/analysis/PetscNonlinearAnalysisBorderedAdapter.hh"

#include <array>
#include <cmath>

#include "doctest.h"

#include "src/analysis/IncrementalControl.hh"
#include <fall_n/Domain.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/Material.hh>
#include "src/materials/update_strategy/lineal/ElasticUpdate.hh"
#include <fall_n/Model.hh>
#include <fall_n/gauss/Legendre.hh>

namespace {

static constexpr std::size_t dim = 3;
using Policy = fall_n::mat::Solid3D;

void create_unit_cube(fall_n::Domain<dim>& domain)
{
    domain.preallocate_node_capacity(8);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    domain.build();
}

} // namespace

TEST_CASE("fixed-control bordered adapter closes an elastic load step")
{
    fall_n::Domain<dim> domain;
    create_unit_cube(domain);

    fall_n::Material<Policy> material{
        fall_n::mat::ContinuumIsotropicElasticMaterial{200.0, 0.30},
        fall_n::mat::ElasticUpdate{}};
    fall_n::Model<Policy, fall_n::kin::SmallStrain, dim> model{domain, material};
    model.fix_x(0.0);
    model.setup();

    for (const std::size_t node_id : {1ul, 3ul, 5ul, 7ul}) {
        model.add_load(node_id, 0.25, 0.0, 0.0);
    }

    fall_n::NonlinearAnalysis<Policy, fall_n::kin::SmallStrain> analysis{&model};
    analysis.begin_incremental(1, 0, fall_n::solve::LoadControl{});

    auto initial = analysis.clone_solution_vector();
    const auto result = fall_n::solve::bordered::solve_petsc_bordered_mixed_control_newton(
        fall_n::solve::bordered::PetscBorderedMixedControlState{
            .unknowns = initial.get(),
            .load_parameter = 1.0},
        [&](const fall_n::solve::bordered::PetscBorderedMixedControlState& state) {
            return fall_n::solve::bordered::make_fixed_control_petsc_bordered_evaluation(
                analysis,
                state,
                1.0,
                fall_n::solve::bordered::PetscNonlinearAnalysisBorderedAdapterSettings{
                    .control_column_step = 1.0e-7});
        },
        fall_n::solve::bordered::PetscBorderedMixedControlNewtonSettings{
            .max_iterations = 8,
            .residual_tolerance = 1.0e-8,
            .constraint_tolerance = 1.0e-12,
            .line_search_enabled = false});

    REQUIRE(result.converged());
    // The fixed-control constraint keeps the target load parameter.
    CHECK(std::abs(result.load_parameter - 1.0) < 1.0e-12);

    // The residual is small at the accepted state.
    auto residual_check = fall_n::solve::bordered::make_fixed_control_petsc_bordered_evaluation(
        analysis,
        fall_n::solve::bordered::PetscBorderedMixedControlState{
            .unknowns = result.unknowns.get(),
            .load_parameter = result.load_parameter},
        1.0);
    PetscReal residual_norm = 0.0;
    VecNorm(residual_check.residual.get(), NORM_2, &residual_norm);
    CHECK(residual_norm < 1.0e-8);

    // The accepted state synchronizes back to the model and advances the clock.
    analysis.apply_incremental_control_parameter(result.load_parameter);
    analysis.accept_external_solution_step(
        result.unknowns.get(),
        result.load_parameter,
        fall_n::NonlinearAnalysis<Policy, fall_n::kin::SmallStrain>::
            IncrementStepDiagnostics{
                .total_newton_iterations = result.iterations,
                .last_function_norm = result.residual_norm,
                .last_solver_profile_label = "bordered-fixed-control-test"});
    PetscReal model_state_norm = 0.0;
    VecNorm(model.displacement(), NORM_2, &model_state_norm);
    CHECK(model_state_norm > 1.0e-12);
    CHECK(std::abs(analysis.current_time() - 1.0) < 1.0e-12);
}
