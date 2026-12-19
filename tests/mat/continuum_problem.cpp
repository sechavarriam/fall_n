// Tests continuum local problems integrated by Newton, direct and tracking local solvers.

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
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/ContinuumProblem.hh>
#include <fall_n/mat/LinearSolver.hh>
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

struct FiniteStrainToyState {
    Eigen::Vector2d q = Eigen::Vector2d::Zero();
};

class FiniteStrainToyRelation {
public:
    using space_type = fall_n::mat::ThreeDimensionalConstitutiveSpace;
    using strain_type = fall_n::mat::Strain<6>;
    using stress_type = fall_n::mat::Stress<6>;
    using tangent_type = fall_n::mat::TangentMatrix<strain_type, stress_type>;
    using state_type = FiniteStrainToyState;

    [[nodiscard]] stress_type stress(const strain_type& k) const {
        return response_from_small_strain(k, embedded_state_);
    }

    [[nodiscard]] tangent_type tangent(const strain_type&) const {
        return has_constant_tangent();
    }

    void commit(const strain_type& k) {
        commit(embedded_state_, k);
    }

    [[nodiscard]] const state_type& state() const {
        return embedded_state_;
    }

    [[nodiscard]] stress_type stress(
        const strain_type& k,
        const state_type& alpha) const
    {
        return response_from_small_strain(k, alpha);
    }

    [[nodiscard]] tangent_type tangent(
        const strain_type&,
        const state_type&) const
    {
        return has_constant_tangent();
    }

    void commit(state_type& alpha, const strain_type& k) const {
        alpha.q[0] = 0.5 * k.components()(0);
        alpha.q[1] = 0.25 * k.components()(1);
    }

    [[nodiscard]] stress_type stress(
        const fall_n::kin::Measures<3>& kin) const
    {
        return response_from_continuum(kin, embedded_state_);
    }

    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<3>&) const
    {
        return has_constant_tangent();
    }

    [[nodiscard]] stress_type stress(
        const fall_n::kin::Measures<3>& kin,
        const state_type& alpha) const
    {
        return response_from_continuum(kin, alpha);
    }

    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<3>&,
        const state_type&) const
    {
        return has_constant_tangent();
    }

    void commit(
        state_type& alpha,
        const fall_n::kin::Measures<3>& kin) const
    {
        alpha.q[0] = 0.5 * kin.green_lagrange.voigt_engineering()(0);
        alpha.q[1] = 0.25 * (kin.detF - 1.0);
    }

private:
    [[nodiscard]] static tangent_type has_constant_tangent() {
        tangent_type C = tangent_type::Zero();
        C(0, 0) = axial_modulus;
        C(1, 1) = volumetric_modulus;
        C(3, 3) = shear_modulus;
        return C;
    }

    [[nodiscard]] static stress_type response_from_small_strain(
        const strain_type& k,
        const state_type& alpha)
    {
        Eigen::Matrix<double, 6, 1> sigma = Eigen::Matrix<double, 6, 1>::Zero();
        sigma(0) = axial_modulus * (k.components()(0) - alpha.q(0));
        sigma(1) = volumetric_modulus * (k.components()(1) - alpha.q(1));
        sigma(3) = shear_modulus * k.components()(3);

        stress_type out;
        out.set_stress(sigma);
        return out;
    }

    [[nodiscard]] static stress_type response_from_continuum(
        const fall_n::kin::Measures<3>& kin,
        const state_type& alpha)
    {
        const auto E = kin.green_lagrange.voigt_engineering();
        const auto e = kin.almansi.voigt_engineering();

        Eigen::Matrix<double, 6, 1> sigma = Eigen::Matrix<double, 6, 1>::Zero();
        sigma(0) = axial_modulus * (E(0) - alpha.q(0));
        sigma(1) = volumetric_modulus * ((kin.detF - 1.0) - alpha.q(1));
        sigma(3) = shear_modulus * e(3);

        stress_type out;
        out.set_stress(sigma);
        return out;
    }

    static constexpr double axial_modulus = 1200.0;
    static constexpr double volumetric_modulus = 2400.0;
    static constexpr double shear_modulus = 350.0;

    state_type embedded_state_{};
};

static_assert(Law<FiniteStrainToyRelation>);
static_assert(InelasticLaw<FiniteStrainToyRelation>);
static_assert(DrivenLaw<FiniteStrainToyRelation>);
static_assert(DeformationLaw<FiniteStrainToyRelation>);
static_assert(DrivenDeformationLaw<FiniteStrainToyRelation>);

struct FiniteStrainToyLocalProblem {
    using unknown_type = Eigen::Vector2d;
    using residual_type = Eigen::Vector2d;
    using jacobian_type = Eigen::Matrix2d;

    template <typename Relation>
    using context_type =
        ProblemContext<Relation, Eigen::Vector2d>;

    template <typename Relation>
    using result_type =
        Response<Relation>;

    template <typename Relation>
    [[nodiscard]] context_type<Relation> make_context(
        const Relation&,
        const fall_n::kin::Measures<Relation::space_type::dim>& kin,
        const typename Relation::state_type& alpha) const
    {
        context_type<Relation> context{};
        context.measures = kin;
        context.committed_state = alpha;
        context.trial_state <<
            0.5 * kin.green_lagrange.voigt_engineering()(0),
            0.25 * (kin.detF - 1.0);
        return context;
    }

    template <typename Relation>
    [[nodiscard]] unknown_type initial_guess(
        const Relation&,
        const context_type<Relation>& context) const
    {
        return context.committed_state.q;
    }

    template <typename Relation>
    [[nodiscard]] residual_type residual(
        const Relation&,
        const context_type<Relation>& context,
        const unknown_type& unknown) const
    {
        return unknown - context.trial_state;
    }

    template <typename Relation>
    [[nodiscard]] jacobian_type jacobian(
        const Relation&,
        const context_type<Relation>&,
        const unknown_type&) const
    {
        return jacobian_type::Identity();
    }

    [[nodiscard]] double residual_norm(const residual_type& residual) const {
        return residual.norm();
    }

    template <typename Relation>
    [[nodiscard]] bool is_inelastic(
        const Relation&,
        const context_type<Relation>& context) const
    {
        return context.measures.is_finite_strain() &&
               context.trial_state.norm() > 1e-14;
    }

    template <typename Relation>
    [[nodiscard]] result_type<Relation> elastic_result(
        const Relation& relation,
        const context_type<Relation>& context) const
    {
        return {
            relation.stress(context.measures, context.committed_state),
            relation.tangent(context.measures, context.committed_state),
            context.committed_state,
            false
        };
    }

    template <typename Relation>
    [[nodiscard]] result_type<Relation> finalize(
        const Relation& relation,
        const context_type<Relation>& context,
        const unknown_type& unknown) const
    {
        auto alpha_new = context.committed_state;
        alpha_new.q = unknown;
        return {
            relation.stress(context.measures, alpha_new),
            relation.tangent(context.measures, alpha_new),
            alpha_new,
            true
        };
    }
};

static_assert(ContinuumProblem<
    FiniteStrainToyLocalProblem,
    FiniteStrainToyRelation>);

struct DirectSingleStepLocalSolver {
    template <typename Problem, typename Relation, typename ContextT>
    [[nodiscard]] auto solve(
        const Problem& problem,
        const Relation& relation,
        const ContextT& context) const
        -> PointReport<typename Problem::unknown_type>
    {
        using UnknownT = typename Problem::unknown_type;

        UnknownT unknown = problem.initial_guess(relation, context);
        const auto residual = problem.residual(relation, context, unknown);
        const auto jacobian = problem.jacobian(relation, context, unknown);
        const auto delta = DirectSolver{}.solve(jacobian, residual);

        detail::advance(unknown, delta);
        unknown = detail::project(problem, unknown);

        const auto final_residual = problem.residual(relation, context, unknown);
        return {
            unknown,
            problem.residual_norm(final_residual) < 1e-12,
            1,
            problem.residual_norm(final_residual)
        };
    }
};

template <typename Problem, typename Relation>
concept DirectContinuumSolverPolicy =
    ProblemSolver<
        DirectSingleStepLocalSolver,
        Problem,
        Relation,
        typename Problem::template context_type<Relation>>;

static_assert(DirectContinuumSolverPolicy<
    FiniteStrainToyLocalProblem,
    FiniteStrainToyRelation>);

struct TrackingSolver {
    bool* called{nullptr};

    template <typename Problem, typename Relation, typename ContextT>
    [[nodiscard]] auto solve(
        const Problem&,
        const Relation&,
        const ContextT&) const
        -> PointReport<typename Problem::unknown_type>
    {
        if (called != nullptr) {
            *called = true;
        }
        return {};
    }
};

using ToyNewtonIntegrator = ProblemUpdate<
    FiniteStrainToyLocalProblem,
    Newton<12>>;

[[nodiscard]] fall_n::kin::Measures<3> make_finite_strain_kinematics() {
    fall_n::math::Tensor2<3> F;
    F(0,0) = 1.08;  F(0,1) = 0.03;  F(0,2) = -0.01;
    F(1,0) = 0.01;  F(1,1) = 0.97;  F(1,2) = 0.02;
    F(2,0) = -0.02; F(2,1) = 0.01;  F(2,2) = 1.05;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();
    return fall_n::kin::make_measures<fall_n::kin::TotalLagrangian>(gp);
}

} // namespace

TEST_CASE("Newton local solver integrates the finite-strain toy problem") {
    using AlgorithmT = fall_n::mat::ContinuumLocalIntegrationAlgorithm<
        FiniteStrainToyLocalProblem,
        Newton<12>>;

    FiniteStrainToyRelation relation{};
    const auto kin = make_finite_strain_kinematics();
    FiniteStrainToyState alpha{};

    const auto result = AlgorithmT{}.integrate(relation, kin, alpha);

    const Eigen::Vector2d expected_state{
        0.5 * kin.green_lagrange.voigt_engineering()(0),
        0.25 * (kin.detF - 1.0)
    };
    const auto expected_stress = relation.stress(kin, result.state);
    const auto expected_tangent = relation.tangent(kin, result.state);

    CHECK(result.inelastic);
    CHECK(max_abs_diff(result.state.q, expected_state) < 1e-12);
    CHECK(max_abs_diff(result.stress.components(), expected_stress.components()) < 1e-12);
    CHECK(max_abs_diff_m(result.tangent, expected_tangent) < 1e-12);
}

TEST_CASE("direct single-step solver matches Newton") {
    using NewtonAlgorithmT = fall_n::mat::ContinuumLocalIntegrationAlgorithm<
        FiniteStrainToyLocalProblem,
        Newton<12>>;
    using DirectAlgorithmT = fall_n::mat::ContinuumLocalIntegrationAlgorithm<
        FiniteStrainToyLocalProblem,
        DirectSingleStepLocalSolver>;

    FiniteStrainToyRelation relation{};
    const auto kin = make_finite_strain_kinematics();
    FiniteStrainToyState alpha{};

    const auto newton_result = NewtonAlgorithmT{}.integrate(relation, kin, alpha);
    const auto direct_result = DirectAlgorithmT{}.integrate(relation, kin, alpha);

    CHECK(max_abs_diff(newton_result.state.q, direct_result.state.q) < 1e-12);
    CHECK(max_abs_diff(newton_result.stress.components(), direct_result.stress.components()) < 1e-12);
    CHECK(max_abs_diff_m(newton_result.tangent, direct_result.tangent) < 1e-12);
}

TEST_CASE("elastic step skips the local solver") {
    using AlgorithmT = fall_n::mat::ContinuumLocalIntegrationAlgorithm<
        FiniteStrainToyLocalProblem,
        TrackingSolver>;

    FiniteStrainToyRelation relation{};
    FiniteStrainToyState alpha{};

    fall_n::kin::Evaluation<3> gp;
    gp.F = fall_n::math::Tensor2<3>::identity();
    gp.detF = 1.0;
    gp.strain = Eigen::Matrix<double, 6, 1>::Zero();
    const auto kin = fall_n::kin::make_measures<fall_n::kin::SmallStrain>(gp);

    bool solver_called = false;
    AlgorithmT algorithm{
        FiniteStrainToyLocalProblem{},
        TrackingSolver{&solver_called}
    };

    const auto result = algorithm.integrate(relation, kin, alpha);

    CHECK(!solver_called);
    CHECK(!result.inelastic);
    CHECK(max_abs_diff(result.state.q, alpha.q) < 1e-14);
}

TEST_CASE("integration through the Material handle") {
    Instance<FiniteStrainToyRelation> site{FiniteStrainToyRelation{}};
    fall_n::Material<Solid3D> material{site, ToyNewtonIntegrator{}};

    const auto kin = make_finite_strain_kinematics();
    const auto state_before = material.strain().components();

    const auto stress_before = material.stress(kin);
    const auto state_after_prediction = material.strain().components();
    material.commit(kin);
    const auto stress_after = material.stress(kin);

    const Eigen::Vector2d expected_state{
        0.5 * kin.green_lagrange.voigt_engineering()(0),
        0.25 * (kin.detF - 1.0)
    };

    CHECK(material.tangent(kin).rows() == 6);
    CHECK(material.tangent(kin).cols() == 6);
    CHECK(max_abs_diff(state_before, state_after_prediction) < 1e-14);
    CHECK(max_abs_diff(material.strain().components(), kin.active_strain_voigt()) < 1e-12);

    Instance<FiniteStrainToyRelation> committed_site{FiniteStrainToyRelation{}};
    committed_site.algorithmic_state().q = expected_state;
    const auto expected_stress =
        committed_site.law().stress(
            kin, committed_site.algorithmic_state());
    CHECK(max_abs_diff(stress_before.components(), expected_stress.components()) < 1e-12);
    CHECK(max_abs_diff(stress_after.components(), expected_stress.components()) < 1e-12);
}

TEST_CASE("integration through a MaterialPoint") {
    Instance<FiniteStrainToyRelation> site{FiniteStrainToyRelation{}};
    fall_n::Material<Solid3D> material{site, ToyNewtonIntegrator{}};
    fall_n::elem::MaterialPoint<Solid3D> point{material};

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.25, 0.5, 0.75});
    gp.set_reference_weight(2.0);
    point.bind(gp);

    const auto kin = make_finite_strain_kinematics();
    point.commit(kin);
    const auto stress = point.stress(kin);

    REQUIRE(point.integration_point() != nullptr);
    CHECK(point.integration_point()->reference_weight() == 2.0);
    CHECK(max_abs_diff(point.strain().components(), kin.active_strain_voigt()) < 1e-12);
    CHECK(stress.components().norm() > 1e-12);
}
