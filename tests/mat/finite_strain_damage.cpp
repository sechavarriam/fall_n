// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the finite-strain Neo-Hookean damage relation: activation threshold, irreversibility,
// the spatial path, consistent tangents and integration at a point asked from the material.

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include "doctest.h"
#include "law_point.hh"

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/ConjugatePair.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/mat/ProblemLaw.hh>
#include <fall_n/Material.hh>

using namespace fall_n::mat;

namespace {

template <typename VecA, typename VecB>
double max_abs_diff(const VecA& a, const VecB& b)
{
    return (a - b).cwiseAbs().maxCoeff();
}

template <typename MatA, typename MatB>
double max_matrix_diff(const MatA& a, const MatB& b)
{
    return (a - b).cwiseAbs().maxCoeff();
}

[[nodiscard]] fall_n::kin::Measures<3> total_measures(double lambda_x)
{
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lambda_x;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();
    return fall_n::kin::make_measures<fall_n::kin::TotalLagrangian>(gp);
}

[[nodiscard]] fall_n::kin::Measures<3> updated_measures(double lambda_x)
{
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lambda_x;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();
    return fall_n::kin::make_measures<fall_n::kin::UpdatedLagrangian>(gp);
}

[[nodiscard]] fall_n::kin::Measures<3> green_measures(double E11)
{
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

struct ExactDamageSolver {
    template <typename Problem, typename LawType, typename Context>
    [[nodiscard]] auto solve(const Problem&, const LawType&, const Context& context) const
        -> PointReport<typename Problem::unknown_type>
    {
        using Unknown = typename Problem::unknown_type;
        Unknown target = Unknown::Zero();
        target(0) = context.trial_state.target_kappa;
        target(1) = context.trial_state.target_damage;
        return {target, true, 1, 0.0};
    }
};

using Damage3D = NeoHookeanDamage<3>;
// The damage law answered through its local problem, with Newton and with the exact solver.
using NewtonDamage = ProblemLaw<Damage3D, DamageProblem, Newton<8>>;
using ExactDamage = ProblemLaw<Damage3D, DamageProblem, ExactDamageSolver>;
static_assert(ConstitutiveLaw<NewtonDamage> && ConstitutiveLaw<ExactDamage>);

static_assert(ConstitutiveLaw<Damage3D>);
static_assert(ContinuumProblem<DamageProblem, Damage3D>);
static_assert(ProblemSolver<ExactDamageSolver,
                            DamageProblem,
                            Damage3D,
                            DamageProblem::context_type<Damage3D>>);

[[nodiscard]] Damage3D make_relation()
{
    const auto model = NeoHookean<3>::from_E_nu(30000.0, 0.20);
    const auto evolution =
        ExponentialDamage{{.kappa0 = 0.020, .kappa_f = 0.050, .residual = 1.0e-6}};
    return Damage3D{model, PositiveStrainNorm<3>{}, evolution};
}

} // namespace

TEST_CASE("damage remains inactive below the threshold")
{
    auto relation = make_relation();
    auto alpha = Damage3D::variables_type{};
    const auto kin = total_measures(1.01);
    const auto undamaged = Hyperelastic{relation.potential()};

    fall_n::test::commit(relation, alpha, kin);
    const auto stress = fall_n::test::stress(relation, kin, alpha);
    const auto tangent = fall_n::test::tangent(relation, kin, alpha);
    const auto undamaged_stress = undamaged.stress(kin);

    // Zero damage, positive history, and the elastic stress and tangent.
    CHECK(std::abs(alpha.damage) < 1.0e-14);
    CHECK(alpha.kappa > 0.0);
    CHECK(max_abs_diff(stress.components(), undamaged_stress.components()) < 1.0e-12);
    CHECK(max_matrix_diff(tangent, undamaged.tangent(kin)) < 1.0e-12);
}

TEST_CASE("damage grows under tension and unloading does not heal it")
{
    auto relation = make_relation();
    auto alpha = Damage3D::variables_type{};

    const auto kin_high = total_measures(1.08);
    fall_n::test::commit(relation, alpha, kin_high);
    const double loaded_damage = alpha.damage;
    const double loaded_kappa = alpha.kappa;

    const auto damaged_stress = fall_n::test::stress(relation, kin_high, alpha);
    const auto undamaged_stress = Hyperelastic{relation.potential()}.stress(kin_high);

    const auto kin_unload = total_measures(1.02);
    fall_n::test::commit(relation, alpha, kin_unload);

    CHECK(loaded_damage > 1.0e-10);
    // Damage reduces the stress.
    CHECK(std::abs(damaged_stress.components()(0)) < std::abs(undamaged_stress.components()(0)));
    // Unloading keeps damage and history.
    CHECK(std::abs(alpha.damage - loaded_damage) < 1.0e-14);
    CHECK(std::abs(alpha.kappa - loaded_kappa) < 1.0e-14);
}

TEST_CASE("spatial path returns the degraded Cauchy stress and tangent")
{
    auto relation = make_relation();
    auto alpha = Damage3D::variables_type{};
    const auto kin_peak = total_measures(1.08);
    fall_n::test::commit(relation, alpha, kin_peak);

    const auto kin_ul = updated_measures(1.04);

    const double g = relation.evolution().degradation(alpha.damage);
    const auto S0 = relation.potential().second_piola_kirchhoff(kin_ul.green_lagrange);
    const auto sigma_expected = fall_n::math::cauchy_stress(S0 * g, kin_ul.F);
    const auto sigma_actual = fall_n::test::stress(relation, kin_ul, alpha);
    const auto sigma_ref_voigt = to_stress<3>(sigma_expected);

    // Evaluate into a concrete matrix: .voigt_matrix() returns a temporary,
    // so an `auto` scaled expression would dangle past this statement.
    const Eigen::Matrix<double, 6, 6> c_expected =
        g * fall_n::math::spatial_tangent(
                relation.potential().material_tangent(kin_ul.green_lagrange), kin_ul.F)
                .matrix();
    const auto c_actual = fall_n::test::tangent(relation, kin_ul, alpha);

    CHECK(max_abs_diff(sigma_actual.components(), sigma_ref_voigt.components()) < 1.0e-12);
    CHECK(max_matrix_diff(c_actual, c_expected) < 1.0e-12);
}

TEST_CASE("active-loading tangent matches a finite difference of the integrated stress")
{
    auto relation = make_relation();
    const auto alpha0 = Damage3D::variables_type{};
    const auto kin = green_measures(0.060);

    const auto result =
        ProblemIntegrator<DamageProblem, Newton<8>>{}.integrate(relation, kin, alpha0);

    const double h = 1.0e-7;
    auto kin_p = green_measures(0.060 + h);
    auto kin_m = green_measures(0.060 - h);
    const auto result_p =
        ProblemIntegrator<DamageProblem, Newton<8>>{}.integrate(relation, kin_p, alpha0);
    const auto result_m =
        ProblemIntegrator<DamageProblem, Newton<8>>{}.integrate(relation, kin_m, alpha0);

    // Evaluate into a concrete vector: .components() returns an Eigen::Ref view
    // by value, so an `auto` expression would dangle past this statement.
    const Eigen::Matrix<double, 6, 1> fd_column =
        (result_p.stress.components() - result_m.stress.components()) / (2.0 * h);

    CHECK(max_abs_diff(fd_column, result.tangent.col(0)) < 5.0e-5);
    CHECK(result.inelastic);
}

TEST_CASE("unloading tangent reduces to the secant")
{
    auto relation = make_relation();
    const auto alpha0 = Damage3D::variables_type{};

    const auto kin_peak = green_measures(0.080);
    const auto peak_result =
        ProblemIntegrator<DamageProblem, Newton<8>>{}.integrate(relation, kin_peak, alpha0);

    const auto kin_unload = green_measures(0.030);
    const auto unload_result = ProblemIntegrator<DamageProblem, Newton<8>>{}.integrate(
        relation, kin_unload, peak_result.variables);

    const double g = relation.evolution().degradation(peak_result.variables.damage);
    const Eigen::Matrix<double, 6, 6> C_secant =
        g * relation.potential().material_tangent(kin_unload.green_lagrange).matrix();

    CHECK(max_matrix_diff(unload_result.tangent, C_secant) < 1.0e-12);
    // Unloading does not reactivate damage.
    CHECK(!unload_result.inelastic);
}

TEST_CASE("Newton local solve matches an exact injected solver")
{
    auto relation = make_relation();
    const auto kin = total_measures(1.07);
    const auto alpha0 = Damage3D::variables_type{};

    using NewtonAlgorithm = ProblemIntegrator<DamageProblem, Newton<8>>;
    using ExactAlgorithm = ProblemIntegrator<DamageProblem, ExactDamageSolver>;

    const auto result_newton = NewtonAlgorithm{}.integrate(relation, kin, alpha0);
    const auto result_exact = ExactAlgorithm{}.integrate(relation, kin, alpha0);

    CHECK(result_newton.inelastic);
    CHECK((std::abs(result_newton.variables.damage - result_exact.variables.damage) < 1.0e-12 &&
           std::abs(result_newton.variables.kappa - result_exact.variables.kappa) < 1.0e-12));
    CHECK(max_abs_diff(result_newton.stress.components(), result_exact.stress.components()) <
          1.0e-12);
    CHECK(max_matrix_diff(result_newton.tangent, result_exact.tangent) < 1.0e-12);
}

TEST_CASE("damage integrates at a point through its local problem, with its fields")
{
    for (const bool exact : {false, true}) {
        auto material = exact ? fall_n::Material{ExactDamage{make_relation()}}.point()
                              : fall_n::Material{NewtonDamage{make_relation()}}.point();
        const auto kin = total_measures(exact ? 1.09 : 1.075);

        const auto state_before = material.strain().components();
        const auto stress_before = material.stress(kin);
        const auto predicted_state = material.strain().components();
        REQUIRE(material.commit(kin) == LawStatus::solved);
        const auto stress_after = material.stress(kin);
        const auto snap = material.named_fields();

        // Prediction has no side effects; commit updates the current state.
        CHECK(max_abs_diff(state_before, predicted_state) < 1.0e-14);
        CHECK(max_abs_diff(material.strain().components(), kin.active_strain_voigt()) < 1.0e-12);
        CHECK((snap.has_damage() && snap.damage.value() > 1.0e-10));
        // The predicted response equals the committed one.
        CHECK(max_abs_diff(stress_before.components(), stress_after.components()) < 1.0e-12);
        CHECK(stress_after.components().norm() > 1.0e-12);
    }
}

// ─── Response at the committed state ───────────────────────

namespace {

using Voigt = Eigen::Matrix<double, 6, 1>;

[[nodiscard]] Strain<6> strain_of(const Voigt& components)
{
    Strain<6> strain;
    strain.set_strain(components);
    return strain;
}

[[nodiscard]] Voigt voigt(double a, double b, double c, double d, double e, double f)
{
    return (Voigt() << a, b, c, d, e, f).finished();
}

[[nodiscard]] Damage3D::variables_type committed_at(const Damage3D& law, const Voigt& strain)
{
    Damage3D::variables_type alpha{};
    fall_n::test::commit(law, alpha, strain_of(strain));
    return alpha;
}

// Central difference of the stress the law returns from the committed state alpha.
[[nodiscard]] Eigen::Matrix<double, 6, 6> difference_tangent(const Damage3D& law,
                                                             const Damage3D::variables_type& alpha,
                                                             const Voigt& strain,
                                                             double h)
{
    Eigen::Matrix<double, 6, 6> C;
    for (int j = 0; j < 6; ++j) {
        Voigt plus = strain;
        Voigt minus = strain;
        plus(j) += h;
        minus(j) -= h;
        const auto s_plus = fall_n::test::stress(law, strain_of(plus), alpha);
        const auto s_minus = fall_n::test::stress(law, strain_of(minus), alpha);
        C.col(j) = (s_plus.components() - s_minus.components()) / (2.0 * h);
    }
    return C;
}

} // namespace

TEST_CASE("the stress at a trial strain carries the damage that strain produces")
{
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
        const auto alpha = kappa_n > 0.0 ? committed_at(law, voigt(kappa_n, 0, 0, 0, 0, 0))
                                         : Damage3D::variables_type{};
        for (const double e : {0.010, 0.030, 0.050, 0.080}) {
            const auto stress =
                fall_n::test::stress(law, strain_of(voigt(e, 0, 0, 0, 0, 0)), alpha);
            const Voigt expected = closed_form(kappa_n, e);
            INFO("kappa_n = " << kappa_n << ", E11 = " << e << ": S11 = " << stress[0]
                              << ", expected " << expected(0));
            CHECK(max_abs_diff(stress.components(), expected) <= 1.0e-12 * expected.norm());
        }
    }
}

TEST_CASE("a direct update returns the stress it commits, as the local problem does")
{
    auto direct = fall_n::Material{make_relation()}.point();
    auto solved = fall_n::Material{NewtonDamage{make_relation()}}.point();

    for (const double stretch : {1.01, 1.04, 1.08, 1.05, 1.10}) {
        for (const bool spatial : {false, true}) {
            const auto kin = spatial ? updated_measures(stretch) : total_measures(stretch);
            const auto predicted = direct.stress(kin);
            const auto reference = solved.stress(kin);
            INFO("stretch " << stretch << ", spatial " << spatial << ": " << predicted[0]
                            << " against " << reference[0]);
            CHECK(max_abs_diff(predicted.components(), reference.components()) < 1.0e-10);
            CHECK(max_matrix_diff(direct.tangent(kin), solved.tangent(kin)) < 1.0e-8);
        }
        const auto kin = total_measures(stretch);
        const auto predicted = direct.stress(kin);
        direct.commit(kin);
        solved.commit(kin);
        const auto committed = direct.stress(kin);
        CHECK(max_abs_diff(predicted.components(), committed.components()) < 1.0e-10);
    }
}

TEST_CASE("the tangent at a committed state is the derivative of the stress it returns")
{
    const auto law = make_relation();
    const Voigt loaded = voigt(0.050, -0.010, -0.008, 0.006, 0.004, 0.010);

    // Y is homogeneous of degree one in the strain, so scale(y) reaches Y = y along loaded.
    const double Y_loaded = law.driver()(strain_of(loaded));
    const auto scaled_to = [&](double y) { return Voigt{loaded * (y / Y_loaded)}; };
    const double kappa0 = law.evolution().threshold();
    const Damage3D::variables_type virgin{};
    const auto damaged = committed_at(law, loaded);

    struct Case {
        const char* name;
        Damage3D::variables_type alpha;
        Voigt strain;
    };
    const Case cases[] = {{"elastic below the threshold", virgin, scaled_to(0.5 * kappa0)},
                          {"just below the threshold", virgin, scaled_to((1.0 - 1.0e-3) * kappa0)},
                          {"just above the threshold", virgin, scaled_to((1.0 + 1.0e-3) * kappa0)},
                          {"loading from the virgin state", virgin, loaded},
                          {"loading past the committed history", damaged, 1.3 * loaded},
                          {"unloading", damaged, 0.6 * loaded},
                          {"reversed strain", damaged, -0.2 * loaded}};

    for (const auto& c : cases) {
        const Eigen::Matrix<double, 6, 6> C =
            fall_n::test::tangent(law, strain_of(c.strain), c.alpha);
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
    const Eigen::Matrix<double, 6, 6> C_corner =
        fall_n::test::tangent(law, strain_of(corner), virgin);
    CHECK((C_corner - g0 * C0.matrix()).norm() < 1.0e-9 * C0.matrix().norm());

    // At the committed strain (Y = kappa_n) the response has another corner, and the tangent is
    // the derivative for further loading. The strain direction loaded increases Y.
    const double h = 1.0e-6;
    const auto at_rest = fall_n::test::stress(law, strain_of(loaded), damaged);
    const auto ahead = fall_n::test::stress(law, strain_of((1.0 + h) * loaded), damaged);
    const Voigt slope = (ahead.components() - at_rest.components()) / h;
    const Voigt predicted = fall_n::test::tangent(law, strain_of(loaded), damaged) * loaded;
    INFO("directional derivative " << slope(0) << ", tangent " << predicted(0));
    CHECK((predicted - slope).norm() < 1.0e-4 * slope.norm());
}

// ─── History of a step without damage growth ─────────────────────────────────

TEST_CASE("the local problem records the history of a step whose damage does not grow")
{
    // Softening scale so short that damage saturates at d = 1 in double precision.
    const Damage3D brittle{
        NeoHookean<3>::from_E_nu(30000.0, 0.20), PositiveStrainNorm<3>{},
        ExponentialDamage{{.kappa0 = 0.020, .kappa_f = 1.0e-4, .residual = 1.0e-6}}};
    using Algorithm = ProblemIntegrator<DamageProblem, Newton<8>>;

    const auto check_history = [&](const Damage3D& law, const Damage3D::variables_type& committed,
                                   double E11) {
        const auto kin = green_measures(E11);
        auto expected = committed;
        fall_n::test::commit(law, expected, kin);
        const auto result = Algorithm{}.integrate(law, kin, committed);
        INFO("E11 = " << E11 << ": kappa = " << result.variables.kappa << ", expected "
                      << expected.kappa);
        CHECK_FALSE(result.inelastic);
        CHECK(result.variables.kappa == expected.kappa);
        CHECK(result.variables.damage == expected.damage);
    };

    // Below the threshold 0.020, and beyond saturation.
    check_history(make_relation(), Damage3D::variables_type{}, 0.010);
    Damage3D::variables_type saturated{};
    fall_n::test::commit(brittle, saturated, green_measures(0.060));
    REQUIRE(saturated.damage == 1.0);
    check_history(brittle, saturated, 0.080);
}

// ─── Drivers that read the carrier of a strain object ────────────────────────

namespace {

// Y = <det F - 1>, read from the carrier only.
struct VolumeGrowth {
    [[nodiscard]] double operator()(const fall_n::kin::Measures<3>& kin) const
    {
        return std::max(0.0, std::max(kin.F.determinant(), kin.detF) - 1.0);
    }
};

// Y = <tr e> with e the Almansi strain.
struct AlmansiTrace {
    [[nodiscard]] double operator()(const fall_n::kin::Measures<3>& kin) const
    {
        return std::max(0.0, kin.almansi.trace());
    }
};

} // namespace

TEST_CASE("a strain object reaches the driver with F, det F and e of that strain")
{
    const auto model = NeoHookean<3>::from_E_nu(30000.0, 0.20);
    const ExponentialDamage evolution{{.kappa0 = 0.020, .kappa_f = 0.050, .residual = 1.0e-6}};

    // Stretches 1.10, 1.02 and 0.97 with a shear: F is not diagonal, and E comes from F.
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 1.10;
    F(1, 1) = 1.02;
    F(2, 2) = 0.97;
    F(0, 1) = 0.05;
    const Strain<6> strain = strain_of(fall_n::math::green_lagrange(F).voigt_engineering());

    // Both driving forces are invariant under the rotation of F, so E alone determines them.
    const FiniteStrainDamage<NeoHookean<3>, VolumeGrowth> by_volume{model, {}, evolution};
    DamageVariables alpha{};
    fall_n::test::commit(by_volume, alpha, strain);
    CHECK(alpha.kappa == doctest::Approx(F.determinant() - 1.0).epsilon(1e-12));

    const FiniteStrainDamage<NeoHookean<3>, AlmansiTrace> by_almansi{model, {}, evolution};
    DamageVariables beta{};
    fall_n::test::commit(by_almansi, beta, strain);
    CHECK(beta.kappa == doctest::Approx(fall_n::math::almansi(F).trace()).epsilon(1e-12));

    // E11 = -0.6 < -1/2 is the strain of no deformation: C = I + 2E is not positive definite.
    DamageVariables untouched{};
    CHECK_THROWS_AS(
        fall_n::test::commit(by_volume, untouched, strain_of(voigt(-0.6, 0, 0, 0, 0, 0))),
        fall_n::DomainError);
}
