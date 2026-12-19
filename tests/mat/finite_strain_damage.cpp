// Tests the finite-strain Neo-Hookean damage relation: activation threshold, irreversibility,
// the spatial path, consistent tangents and integration through Material and MaterialPoint.

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/detail/scope.hh>
#include <fall_n/kin.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/elem/MaterialPoint.hh>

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
        -> PointReport<typename Problem::unknown_type>
    {
        using UnknownT = typename Problem::unknown_type;
        UnknownT target = UnknownT::Zero();
        target(0) = context.trial_state.target_kappa;
        target(1) = context.trial_state.target_damage;
        return {target, true, 1, 0.0};
    }
};

using DamageRelation = NeoHookeanDamage<3>;
using DamageLocalProblem = DamageProblem;
using DamageNewtonIntegrator = ProblemUpdate<
    DamageLocalProblem,
    Newton<8>>;
using DamageExactIntegrator = ProblemUpdate<
    DamageLocalProblem,
    ExactDamageLocalSolver>;

static_assert(Law<DamageRelation>);
static_assert(InelasticLaw<DamageRelation>);
static_assert(DrivenLaw<DamageRelation>);
static_assert(DeformationLaw<DamageRelation>);
static_assert(DrivenDeformationLaw<DamageRelation>);
static_assert(ContinuumProblem<DamageLocalProblem, DamageRelation>);
static_assert(ProblemSolver<
    ExactDamageLocalSolver,
    DamageLocalProblem,
    DamageRelation,
    DamageLocalProblem::context_type<DamageRelation>>);

[[nodiscard]] DamageRelation make_relation() {
    const auto model = NeoHookean<3>::from_E_nu(30000.0, 0.20);
    const auto evolution =
        fall_n::mat::ExponentialDamageEvolution{{.kappa0 = 0.020, .kappa_f = 0.050,
                                                 .residual = 1.0e-6}};
    return DamageRelation{model, PositiveStrainNorm<3>{}, evolution};
}

} // namespace

TEST_CASE("damage remains inactive below the threshold") {
    auto relation = make_relation();
    auto alpha = DamageRelation::state_type{};
    const auto kin = make_total_lagrangian_kinematics(1.01);
    const auto undamaged = fall_n::mat::HyperelasticRelation{relation.potential()};

    relation.commit(alpha, kin);
    const auto stress = relation.stress(kin, alpha);
    const auto tangent = relation.tangent(kin, alpha);
    const auto undamaged_stress = undamaged.stress(kin);

    // Zero damage, positive history, and the elastic stress and tangent.
    CHECK(std::abs(alpha.damage) < 1.0e-14);
    CHECK(alpha.kappa > 0.0);
    CHECK(max_abs_diff(stress.components(), undamaged_stress.components()) < 1.0e-12);
    CHECK(max_abs_diff_m(tangent, undamaged.tangent(kin)) < 1.0e-12);
}

TEST_CASE("damage grows under tension and unloading does not heal it") {
    auto relation = make_relation();
    auto alpha = DamageRelation::state_type{};

    const auto kin_high = make_total_lagrangian_kinematics(1.08);
    relation.commit(alpha, kin_high);
    const double damage_after_loading = alpha.damage;
    const double kappa_after_loading = alpha.kappa;

    const auto damaged_stress = relation.stress(kin_high, alpha);
    const auto undamaged_stress =
        fall_n::mat::HyperelasticRelation{relation.potential()}.stress(kin_high);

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
    auto alpha = DamageRelation::state_type{};
    const auto kin_peak = make_total_lagrangian_kinematics(1.08);
    relation.commit(alpha, kin_peak);

    const auto kin_ul = make_updated_lagrangian_kinematics(1.04);

    const double g = relation.evolution().degradation(alpha.damage);
    const auto S0 = relation.potential().second_piola_kirchhoff(kin_ul.green_lagrange);
    const auto sigma_expected = fall_n::math::cauchy_stress(S0 * g, kin_ul.F);
    const auto sigma_actual = relation.stress(kin_ul, alpha);
    const auto sigma_expected_voigt = to_stress<3>(sigma_expected);

    // Evaluate into a concrete matrix: .voigt_matrix() returns a temporary,
    // so an `auto` scaled expression would dangle past this statement.
    const Eigen::Matrix<double, 6, 6> c_expected =
        g * fall_n::math::spatial_tangent(
                relation.potential().material_tangent(kin_ul.green_lagrange),
                kin_ul.F).matrix();
    const auto c_actual = relation.tangent(kin_ul, alpha);

    CHECK(max_abs_diff(sigma_actual.components(),
                       sigma_expected_voigt.components()) < 1.0e-12);
    CHECK(max_abs_diff_m(c_actual, c_expected) < 1.0e-12);
}

TEST_CASE("active-loading tangent matches a finite difference of the integrated stress") {
    auto relation = make_relation();
    const auto alpha0 = DamageRelation::state_type{};
    const auto kin = make_green_lagrange_reference_kinematics(0.060);

    const auto result =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, Newton<8>>{}
            .integrate(relation, kin, alpha0);

    const double h = 1.0e-7;
    auto kin_p = make_green_lagrange_reference_kinematics(0.060 + h);
    auto kin_m = make_green_lagrange_reference_kinematics(0.060 - h);
    const auto result_p =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, Newton<8>>{}
            .integrate(relation, kin_p, alpha0);
    const auto result_m =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, Newton<8>>{}
            .integrate(relation, kin_m, alpha0);

    // Evaluate into a concrete vector: .components() returns an Eigen::Ref view
    // by value, so an `auto` expression would dangle past this statement.
    const Eigen::Matrix<double, 6, 1> fd_column =
        (result_p.stress.components() - result_m.stress.components()) / (2.0 * h);

    CHECK(max_abs_diff(fd_column, result.tangent.col(0)) < 5.0e-5);
    CHECK(result.inelastic);
}

TEST_CASE("unloading tangent reduces to the secant") {
    auto relation = make_relation();
    const auto alpha0 = DamageRelation::state_type{};

    const auto kin_peak = make_green_lagrange_reference_kinematics(0.080);
    const auto peak_result =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, Newton<8>>{}
            .integrate(relation, kin_peak, alpha0);

    const auto kin_unload = make_green_lagrange_reference_kinematics(0.030);
    const auto unload_result =
        fall_n::mat::ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, Newton<8>>{}
            .integrate(relation, kin_unload, peak_result.state);

    const double g =
        relation.evolution().degradation(peak_result.state.damage);
    const Eigen::Matrix<double, 6, 6> C_secant =
        g * relation.potential().material_tangent(kin_unload.green_lagrange).matrix();

    CHECK(max_abs_diff_m(unload_result.tangent, C_secant) < 1.0e-12);
    // Unloading does not reactivate damage.
    CHECK(!unload_result.inelastic);
}

TEST_CASE("Newton local solve matches an exact injected solver") {
    auto relation = make_relation();
    const auto kin = make_total_lagrangian_kinematics(1.07);
    const auto alpha0 = DamageRelation::state_type{};

    using NewtonAlgorithm = fall_n::mat::ContinuumLocalIntegrationAlgorithm<
        DamageLocalProblem,
        Newton<8>>;
    using ExactAlgorithm = fall_n::mat::ContinuumLocalIntegrationAlgorithm<
        DamageLocalProblem,
        ExactDamageLocalSolver>;

    const auto result_newton = NewtonAlgorithm{}.integrate(relation, kin, alpha0);
    const auto result_exact = ExactAlgorithm{}.integrate(relation, kin, alpha0);

    CHECK(result_newton.inelastic);
    CHECK((std::abs(result_newton.state.damage -
                    result_exact.state.damage) < 1.0e-12 &&
           std::abs(result_newton.state.kappa -
                    result_exact.state.kappa) < 1.0e-12));
    CHECK(max_abs_diff(result_newton.stress.components(),
                       result_exact.stress.components()) < 1.0e-12);
    CHECK(max_abs_diff_m(result_newton.tangent, result_exact.tangent) < 1.0e-12);
}

TEST_CASE("damage integrates through the material handle and its snapshot") {
    fall_n::mat::NeoHookeanDamageMaterial3D site{make_relation()};
    fall_n::Material<Solid3D> material{site, DamageNewtonIntegrator{}};
    const auto kin = make_total_lagrangian_kinematics(1.075);

    const auto state_before = material.strain().components();
    const auto stress_before = material.stress(kin);
    const auto state_after_prediction = material.strain().components();
    material.commit(kin);
    const auto stress_after = material.stress(kin);
    const auto snap = material.field_snapshot();

    // Prediction has no side effects; commit updates the current state.
    CHECK(max_abs_diff(state_before, state_after_prediction) < 1.0e-14);
    CHECK(max_abs_diff(material.strain().components(),
                       kin.active_strain_voigt()) < 1.0e-12);
    CHECK((snap.has_damage() && snap.damage.value() > 1.0e-10));
    // The predicted response equals the committed one.
    CHECK(max_abs_diff(stress_before.components(), stress_after.components()) < 1.0e-12);
}

TEST_CASE("damage integrates through a material point") {
    fall_n::mat::NeoHookeanDamageMaterial3D site{make_relation()};
    fall_n::Material<Solid3D> material{site, DamageExactIntegrator{}};
    fall_n::elem::MaterialPoint<Solid3D> point{material};

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.2, 0.3, 0.4});
    gp.set_reference_weight(1.5);
    point.bind(gp);

    const auto kin = make_total_lagrangian_kinematics(1.09);
    point.commit(kin);
    const auto snap = point.snapshot();
    const auto stress = point.stress(kin);

    // The point binds its Gauss site.
    CHECK((point.integration_point() != nullptr &&
           std::abs(point.integration_point()->reference_weight() - 1.5) < 1.0e-14));
    CHECK((snap.has_damage() && snap.damage.value() > 1.0e-10));
    CHECK(stress.components().norm() > 1.0e-12);
}

// ─── Response at the committed state (InelasticUpdate) ───────────────────────

namespace {

using Voigt = Eigen::Matrix<double, 6, 1>;

[[nodiscard]] Strain<6> strain_of(const Voigt& components) {
    Strain<6> strain;
    strain.set_strain(components);
    return strain;
}

[[nodiscard]] Voigt voigt(double a, double b, double c, double d, double e, double f) {
    return (Voigt() << a, b, c, d, e, f).finished();
}

[[nodiscard]] DamageRelation::state_type committed_at(
    const DamageRelation& law, const Voigt& strain) {
    DamageRelation::state_type alpha{};
    law.commit(alpha, strain_of(strain));
    return alpha;
}

// Central difference of the stress the law returns from the committed state alpha.
[[nodiscard]] Eigen::Matrix<double, 6, 6> difference_tangent(
    const DamageRelation& law,
    const DamageRelation::state_type& alpha,
    const Voigt& strain,
    double h) {
    Eigen::Matrix<double, 6, 6> C;
    for (int j = 0; j < 6; ++j) {
        Voigt plus = strain;
        Voigt minus = strain;
        plus(j) += h;
        minus(j) -= h;
        const auto s_plus = law.stress(strain_of(plus), alpha);
        const auto s_minus = law.stress(strain_of(minus), alpha);
        C.col(j) = (s_plus.components() - s_minus.components()) / (2.0 * h);
    }
    return C;
}

} // namespace

TEST_CASE("the stress at a trial strain carries the damage that strain produces") {
    const auto law = make_relation();
    const auto& evolution = law.evolution();

    // Uniaxial strain E11 = e > 0, for which Y = e: S = g(d(max(kappa_n, e))) S0(e).
    const auto closed_form = [&](double kappa_n, double e) {
        const double g = evolution.degradation(evolution.damage(std::max(kappa_n, e)));
        const auto S0 = law.potential().second_piola_kirchhoff(
            fall_n::math::SymmetricTensor2<3>{e, 0.0, 0.0, 0.0, 0.0, 0.0});
        return Voigt{g * S0.voigt()};
    };

    for (const double kappa_n : {0.0, 0.030, 0.060}) {
        const auto alpha = kappa_n > 0.0
            ? committed_at(law, voigt(kappa_n, 0, 0, 0, 0, 0))
            : DamageRelation::state_type{};
        for (const double e : {0.010, 0.030, 0.050, 0.080}) {
            const auto stress = law.stress(strain_of(voigt(e, 0, 0, 0, 0, 0)), alpha);
            const Voigt expected = closed_form(kappa_n, e);
            INFO("kappa_n = " << kappa_n << ", E11 = " << e << ": S11 = "
                              << stress[0] << ", expected " << expected(0));
            CHECK(max_abs_diff(stress.components(), expected) <= 1.0e-12 * expected.norm());
        }
    }
}

TEST_CASE("a direct update returns the stress it commits, as the local problem does") {
    fall_n::Material<Solid3D> direct{
        fall_n::mat::NeoHookeanDamageMaterial3D{make_relation()}, InelasticUpdate{}};
    fall_n::Material<Solid3D> solved{
        fall_n::mat::NeoHookeanDamageMaterial3D{make_relation()}, DamageNewtonIntegrator{}};

    for (const double stretch : {1.01, 1.04, 1.08, 1.05, 1.10}) {
        for (const bool spatial : {false, true}) {
            const auto kin = spatial ? make_updated_lagrangian_kinematics(stretch)
                                     : make_total_lagrangian_kinematics(stretch);
            const auto predicted = direct.stress(kin);
            const auto reference = solved.stress(kin);
            INFO("stretch " << stretch << ", spatial " << spatial << ": "
                            << predicted[0] << " against " << reference[0]);
            CHECK(max_abs_diff(predicted.components(), reference.components()) < 1.0e-10);
            CHECK(max_abs_diff_m(direct.tangent(kin), solved.tangent(kin)) < 1.0e-8);
        }
        const auto kin = make_total_lagrangian_kinematics(stretch);
        const auto predicted = direct.stress(kin);
        direct.commit(kin);
        solved.commit(kin);
        const auto committed = direct.stress(kin);
        CHECK(max_abs_diff(predicted.components(), committed.components()) < 1.0e-10);
    }
}

TEST_CASE("the tangent at a committed state is the derivative of the stress it returns") {
    const auto law = make_relation();
    const Voigt loaded = voigt(0.050, -0.010, -0.008, 0.006, 0.004, 0.010);

    // Y is homogeneous of degree one in the strain, so scale(y) reaches Y = y along loaded.
    const double Y_loaded = law.driver()(strain_of(loaded));
    const auto scaled_to = [&](double y) { return Voigt{loaded * (y / Y_loaded)}; };
    const double kappa0 = law.evolution().threshold();
    const DamageRelation::state_type virgin{};
    const auto damaged = committed_at(law, loaded);

    struct Case {
        const char* name;
        DamageRelation::state_type alpha;
        Voigt strain;
    };
    const Case cases[] = {
        {"elastic below the threshold", virgin, scaled_to(0.5 * kappa0)},
        {"just below the threshold", virgin, scaled_to((1.0 - 1.0e-3) * kappa0)},
        {"just above the threshold", virgin, scaled_to((1.0 + 1.0e-3) * kappa0)},
        {"loading from the virgin state", virgin, loaded},
        {"loading past the committed history", damaged, 1.3 * loaded},
        {"unloading", damaged, 0.6 * loaded},
        {"reversed strain", damaged, -0.2 * loaded}};

    for (const auto& c : cases) {
        const Eigen::Matrix<double, 6, 6> C = law.tangent(strain_of(c.strain), c.alpha);
        const auto C_fd = difference_tangent(law, c.alpha, c.strain, 1.0e-7);
        const double gap = (C - C_fd).norm() / C_fd.norm();
        INFO(c.name << ": relative gap " << gap);
        CHECK(gap < 1.0e-6);
    }

    // At the threshold itself the response has a corner. The tangent is the elastic one, the
    // derivative from below.
    const Voigt corner = scaled_to(kappa0);
    const auto C0 = law.potential().material_tangent(to_tensor<3>(strain_of(corner)));
    const double g0 = law.evolution().degradation(0.0);
    const Eigen::Matrix<double, 6, 6> C_corner = law.tangent(strain_of(corner), virgin);
    CHECK((C_corner - g0 * C0.matrix()).norm() < 1.0e-9 * C0.matrix().norm());

    // At the committed strain (Y = kappa_n) the response has another corner, and the tangent is
    // the derivative for further loading. The strain direction loaded increases Y.
    const double h = 1.0e-6;
    const auto at_rest = law.stress(strain_of(loaded), damaged);
    const auto ahead = law.stress(strain_of((1.0 + h) * loaded), damaged);
    const Voigt slope = (ahead.components() - at_rest.components()) / h;
    const Voigt predicted = law.tangent(strain_of(loaded), damaged) * loaded;
    INFO("directional derivative " << slope(0) << ", tangent " << predicted(0));
    CHECK((predicted - slope).norm() < 1.0e-4 * slope.norm());
}

// ─── History of a step without damage growth ─────────────────────────────────

TEST_CASE("the local problem records the history of a step whose damage does not grow") {
    // Softening scale so short that damage saturates at d = 1 in double precision.
    const DamageRelation brittle{
        NeoHookean<3>::from_E_nu(30000.0, 0.20),
        PositiveStrainNorm<3>{},
        ExponentialDamageEvolution{{.kappa0 = 0.020, .kappa_f = 1.0e-4, .residual = 1.0e-6}}};
    using Algorithm = ContinuumLocalIntegrationAlgorithm<DamageLocalProblem, Newton<8>>;

    const auto check_history = [&](const DamageRelation& law,
                                   const DamageRelation::state_type& committed,
                                   double E11) {
        const auto kin = make_green_lagrange_reference_kinematics(E11);
        auto expected = committed;
        law.commit(expected, kin);
        const auto result = Algorithm{}.integrate(law, kin, committed);
        INFO("E11 = " << E11 << ": kappa = " << result.state.kappa
                      << ", expected " << expected.kappa);
        CHECK_FALSE(result.inelastic);
        CHECK(result.state.kappa == expected.kappa);
        CHECK(result.state.damage == expected.damage);
    };

    // Below the threshold 0.020, and beyond saturation.
    check_history(make_relation(), DamageRelation::state_type{}, 0.010);
    DamageRelation::state_type saturated{};
    brittle.commit(saturated, make_green_lagrange_reference_kinematics(0.060));
    REQUIRE(saturated.damage == 1.0);
    check_history(brittle, saturated, 0.080);
}

// ─── Drivers that read the carrier of a strain object ────────────────────────

namespace {

// Y = <det F - 1>, read from the carrier only.
struct VolumeGrowth {
    [[nodiscard]] double operator()(const fall_n::kin::Measures<3>& kin) const {
        return std::max(0.0, std::max(kin.F.determinant(), kin.detF) - 1.0);
    }
};

// Y = <tr e> with e the Almansi strain.
struct AlmansiTrace {
    [[nodiscard]] double operator()(const fall_n::kin::Measures<3>& kin) const {
        return std::max(0.0, kin.almansi.trace());
    }
};

} // namespace

TEST_CASE("a strain object reaches the driver with F, det F and e of that strain") {
    const auto model = NeoHookean<3>::from_E_nu(30000.0, 0.20);
    const ExponentialDamageEvolution evolution{{.kappa0 = 0.020, .kappa_f = 0.050,
                                                .residual = 1.0e-6}};

    // Stretches 1.10, 1.02 and 0.97 with a shear: F is not diagonal, and E comes from F.
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 1.10;
    F(1, 1) = 1.02;
    F(2, 2) = 0.97;
    F(0, 1) = 0.05;
    const Strain<6> strain = strain_of(fall_n::math::green_lagrange(F).voigt_engineering());

    // Both driving forces are invariant under the rotation of F, so E alone determines them.
    const FiniteStrainDamage<NeoHookean<3>, VolumeGrowth> by_volume{model, {}, evolution};
    DamageState alpha{};
    by_volume.commit(alpha, strain);
    CHECK(alpha.kappa == doctest::Approx(F.determinant() - 1.0).epsilon(1e-12));

    const FiniteStrainDamage<NeoHookean<3>, AlmansiTrace> by_almansi{model, {}, evolution};
    DamageState beta{};
    by_almansi.commit(beta, strain);
    CHECK(beta.kappa == doctest::Approx(fall_n::math::almansi(F).trace()).epsilon(1e-12));

    // E11 = -0.6 < -1/2 is the strain of no deformation: C = I + 2E is not positive definite.
    DamageState untouched{};
    CHECK_THROWS_AS(
        by_volume.commit(untouched, strain_of(voigt(-0.6, 0, 0, 0, 0, 0))),
        fall_n::util::DomainError);
}
