// Tests the finite-strain Neo-Hookean damage relation: activation threshold, irreversibility,
// the spatial path, consistent tangents and integration through Material and MaterialPoint.

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/continuum/Continuum.hh"
#include "src/materials/ConstitutiveIntegrator.hh"
#include "src/materials/LinealElasticMaterial.hh"
#include "src/materials/Material.hh"
#include "src/materials/local_problem/NewtonLocalSolver.hh"
#include "src/model/MaterialPoint.hh"

using namespace fall_n::mat;

namespace {

template <typename VecA, typename VecB>
double max_abs_diff(const VecA& a, const VecB& b) {
    return (a - b).cwiseAbs().maxCoeff();
}

template <typename MatA, typename MatB>
double max_abs_diff_m(const MatA& a, const MatB& b) {
    return (a - b).cwiseAbs().maxCoeff();
}

[[nodiscard]] fall_n::kin::Measures<3> make_total_lagrangian_kinematics(double lambda_x) {
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lambda_x;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();
    return fall_n::kin::make_measures<fall_n::kin::TotalLagrangian>(gp);
}

[[nodiscard]] fall_n::kin::Measures<3> make_updated_lagrangian_kinematics(double lambda_x) {
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lambda_x;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();
    return fall_n::kin::make_measures<fall_n::kin::UpdatedLagrangian>(gp);
}

[[nodiscard]] fall_n::kin::Measures<3> make_green_lagrange_reference_kinematics(
    double E11) {
    fall_n::kin::Measures<3> kin;
    kin.strain_measure = fall_n::kin::StrainMeasure::green_lagrange;
    kin.stress_measure = fall_n::kin::StressMeasure::second_piola;
    kin.green_lagrange = fall_n::math::SymmetricTensor2<3>{E11, 0.0, 0.0, 0.0, 0.0, 0.0};
    kin.infinitesimal = kin.green_lagrange;
    kin.almansi = kin.green_lagrange;
    kin.strain = kin.green_lagrange.voigt_engineering();
    kin.F = fall_n::math::Tensor2<3>::identity();
    kin.detF = 1.0;
    return kin;
}

struct ExactDamageLocalSolver {
    template <typename Problem, typename Relation, typename ContextT>
    [[nodiscard]] auto solve(
        const Problem&,
        const Relation&,
        const ContextT& context) const
        -> fall_n::mat::LocalNewtonSolveResult<typename Problem::UnknownT>
    {
        using UnknownT = typename Problem::UnknownT;
        UnknownT target = UnknownT::Zero();
        target(0) = context.trial_state.target_kappa;
        target(1) = context.trial_state.target_damage;
        return {target, true, 1, 0.0};
    }
};

using DamageRelation = fall_n::mat::NeoHookeanDamageRelation<3>;
using DamageLocalProblem = fall_n::mat::RateIndependentDamageLocalProblem;
using DamageNewtonIntegrator = fall_n::mat::ContinuumLocalProblemIntegrator<
    DamageLocalProblem,
    fall_n::mat::NewtonLocalSolver<8>>;
using DamageExactIntegrator = fall_n::mat::ContinuumLocalProblemIntegrator<
    DamageLocalProblem,
    ExactDamageLocalSolver>;

static_assert(fall_n::mat::ConstitutiveRelation<DamageRelation>);
static_assert(fall_n::mat::InelasticConstitutiveRelation<DamageRelation>);
static_assert(fall_n::mat::ExternallyStateDrivenConstitutiveRelation<DamageRelation>);
static_assert(fall_n::mat::ContinuumKinematicsAwareConstitutiveRelation<DamageRelation>);
static_assert(fall_n::mat::ExternallyStateDrivenContinuumRelation<DamageRelation>);
static_assert(fall_n::mat::ContinuumLocalProblemPolicy<DamageLocalProblem, DamageRelation>);
static_assert(fall_n::mat::LocalNonlinearSolverPolicy<
    ExactDamageLocalSolver,
    DamageLocalProblem,
    DamageRelation,
    DamageLocalProblem::ContextT<DamageRelation>>);

[[nodiscard]] DamageRelation make_relation() {
    const auto model = fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(30000.0, 0.20);
    const auto evolution =
        fall_n::mat::ExponentialDamageEvolution{0.020, 0.050, 1.0e-6};
    return DamageRelation{model, fall_n::mat::PositiveGreenLagrangeEquivalentStrain<3>{}, evolution};
}

} // namespace

TEST_CASE("damage remains inactive below the threshold") {
    auto relation = make_relation();
    auto alpha = DamageRelation::InternalVariablesT{};
    const auto kin = make_total_lagrangian_kinematics(1.01);
    const auto undamaged = fall_n::mat::HyperelasticRelation{relation.model()};

    relation.commit(alpha, kin);
    const auto stress = relation.compute_response(kin, alpha);
    const auto tangent = relation.tangent(kin, alpha);
    const auto undamaged_stress = undamaged.compute_response(kin);

    // Zero damage, positive history, and the elastic stress and tangent.
    CHECK(std::abs(alpha.damage) < 1.0e-14);
    CHECK(alpha.kappa > 0.0);
    CHECK(max_abs_diff(stress.components(), undamaged_stress.components()) < 1.0e-12);
    CHECK(max_abs_diff_m(tangent, undamaged.tangent(kin)) < 1.0e-12);
}

TEST_CASE("damage grows under tension and unloading does not heal it") {
    auto relation = make_relation();
    auto alpha = DamageRelation::InternalVariablesT{};

    const auto kin_high = make_total_lagrangian_kinematics(1.08);
    relation.commit(alpha, kin_high);
    const double damage_after_loading = alpha.damage;
    const double kappa_after_loading = alpha.kappa;

    const auto damaged_stress = relation.compute_response(kin_high, alpha);
    const auto undamaged_stress =
        fall_n::mat::HyperelasticRelation{relation.model()}.compute_response(kin_high);

    const auto kin_unload = make_total_lagrangian_kinematics(1.02);
    relation.commit(alpha, kin_unload);

    CHECK(damage_after_loading > 1.0e-10);
    // Damage reduces the stress.
    CHECK(std::abs(damaged_stress.components()(0)) <
          std::abs(undamaged_stress.components()(0)));
    // Unloading keeps damage and history.
    CHECK(std::abs(alpha.damage - damage_after_loading) < 1.0e-14);
    CHECK(std::abs(alpha.kappa - kappa_after_loading) < 1.0e-14);
}

TEST_CASE("spatial path returns the degraded Cauchy stress and tangent") {
    auto relation = make_relation();
    auto alpha = DamageRelation::InternalVariablesT{};
    const auto kin_peak = make_total_lagrangian_kinematics(1.08);
    relation.commit(alpha, kin_peak);

    const auto kin_ul = make_updated_lagrangian_kinematics(1.04);

    const double g = relation.damage_evolution().degradation(alpha.damage);
    const auto S0 = relation.model().second_piola_kirchhoff(kin_ul.green_lagrange);
    const auto sigma_expected = fall_n::math::cauchy_stress(S0 * g, kin_ul.F);
    const auto sigma_actual = relation.compute_response(kin_ul, alpha);
    const auto sigma_expected_voigt = fall_n::mat::tensor_to_stress<3>(sigma_expected);

    // Evaluate into a concrete matrix: .voigt_matrix() returns a temporary,
    // so an `auto` scaled expression would dangle past this statement.
    const Eigen::Matrix<double, 6, 6> c_expected =
        g * fall_n::math::spatial_tangent(
                relation.model().material_tangent(kin_ul.green_lagrange),
                kin_ul.F).matrix();
    const auto c_actual = relation.tangent(kin_ul, alpha);

    CHECK(max_abs_diff(sigma_actual.components(),
                       sigma_expected_voigt.components()) < 1.0e-12);
    CHECK(max_abs_diff_m(c_actual, c_expected) < 1.0e-12);
}

TEST_CASE("active-loading tangent matches a finite difference of the integrated stress") {
    auto relation = make_relation();
    const auto alpha0 = DamageRelation::InternalVariablesT{};
    const auto kin = make_green_lagrange_reference_kinematics(0.060);

    const auto result =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, fall_n::mat::NewtonLocalSolver<8>>{}
            .integrate(relation, kin, alpha0);

    const double h = 1.0e-7;
    auto kin_p = make_green_lagrange_reference_kinematics(0.060 + h);
    auto kin_m = make_green_lagrange_reference_kinematics(0.060 - h);
    const auto result_p =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, fall_n::mat::NewtonLocalSolver<8>>{}
            .integrate(relation, kin_p, alpha0);
    const auto result_m =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, fall_n::mat::NewtonLocalSolver<8>>{}
            .integrate(relation, kin_m, alpha0);

    // Evaluate into a concrete vector: .components() returns an Eigen::Ref view
    // by value, so an `auto` expression would dangle past this statement.
    const Eigen::Matrix<double, 6, 1> fd_column =
        (result_p.response.components() - result_m.response.components()) / (2.0 * h);

    CHECK(max_abs_diff(fd_column, result.tangent.col(0)) < 5.0e-5);
    CHECK(result.inelastic);
}

TEST_CASE("unloading tangent reduces to the secant") {
    auto relation = make_relation();
    const auto alpha0 = DamageRelation::InternalVariablesT{};

    const auto kin_peak = make_green_lagrange_reference_kinematics(0.080);
    const auto peak_result =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, fall_n::mat::NewtonLocalSolver<8>>{}
            .integrate(relation, kin_peak, alpha0);

    const auto kin_unload = make_green_lagrange_reference_kinematics(0.030);
    const auto unload_result =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, fall_n::mat::NewtonLocalSolver<8>>{}
            .integrate(relation, kin_unload, peak_result.algorithmic_state);

    const double g =
        relation.damage_evolution().degradation(peak_result.algorithmic_state.damage);
    const Eigen::Matrix<double, 6, 6> C_secant =
        g * relation.model().material_tangent(kin_unload.green_lagrange).matrix();

    CHECK(max_abs_diff_m(unload_result.tangent, C_secant) < 1.0e-12);
    // Unloading does not reactivate damage.
    CHECK(!unload_result.inelastic);
}

TEST_CASE("Newton local solve matches an exact injected solver") {
    auto relation = make_relation();
    const auto kin = make_total_lagrangian_kinematics(1.07);
    const auto alpha0 = DamageRelation::InternalVariablesT{};

    using NewtonAlgorithm = fall_n::mat::ContinuumLocalIntegrationAlgorithm<
        DamageLocalProblem,
        fall_n::mat::NewtonLocalSolver<8>>;
    using ExactAlgorithm = fall_n::mat::ContinuumLocalIntegrationAlgorithm<
        DamageLocalProblem,
        ExactDamageLocalSolver>;

    const auto result_newton = NewtonAlgorithm{}.integrate(relation, kin, alpha0);
    const auto result_exact = ExactAlgorithm{}.integrate(relation, kin, alpha0);

    CHECK(result_newton.inelastic);
    CHECK((std::abs(result_newton.algorithmic_state.damage -
                    result_exact.algorithmic_state.damage) < 1.0e-12 &&
           std::abs(result_newton.algorithmic_state.kappa -
                    result_exact.algorithmic_state.kappa) < 1.0e-12));
    CHECK(max_abs_diff(result_newton.response.components(),
                       result_exact.response.components()) < 1.0e-12);
    CHECK(max_abs_diff_m(result_newton.tangent, result_exact.tangent) < 1.0e-12);
}

TEST_CASE("damage integrates through the material handle and its snapshot") {
    fall_n::mat::NeoHookeanDamageMaterial3D site{make_relation()};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{site, DamageNewtonIntegrator{}};
    const auto kin = make_total_lagrangian_kinematics(1.075);

    const auto state_before = material.current_state().components();
    const auto stress_before = material.compute_response(kin);
    const auto state_after_prediction = material.current_state().components();
    material.commit(kin);
    const auto stress_after = material.compute_response(kin);
    const auto snap = material.internal_field_snapshot();

    // Prediction has no side effects; commit updates the current state.
    CHECK(max_abs_diff(state_before, state_after_prediction) < 1.0e-14);
    CHECK(max_abs_diff(material.current_state().components(),
                       kin.active_strain_voigt()) < 1.0e-12);
    CHECK((snap.has_damage() && snap.damage.value() > 1.0e-10));
    // The predicted response equals the committed one.
    CHECK(max_abs_diff(stress_before.components(), stress_after.components()) < 1.0e-12);
}

TEST_CASE("damage integrates through a material point") {
    fall_n::mat::NeoHookeanDamageMaterial3D site{make_relation()};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{site, DamageExactIntegrator{}};
    MaterialPoint<fall_n::mat::ThreeDimensionalMaterial> point{material};

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.2, 0.3, 0.4});
    gp.set_weight(1.5);
    point.bind_integration_point(gp);

    const auto kin = make_total_lagrangian_kinematics(1.09);
    point.commit(kin);
    const auto snap = point.internal_field_snapshot();
    const auto stress = point.compute_response(kin);

    // The point binds its Gauss site.
    CHECK((point.integration_point() != nullptr &&
           std::abs(point.integration_point()->weight() - 1.5) < 1.0e-14));
    CHECK((snap.has_damage() && snap.damage.value() > 1.0e-10));
    CHECK(stress.components().norm() > 1.0e-12);
}
