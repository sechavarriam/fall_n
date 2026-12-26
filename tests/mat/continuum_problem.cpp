// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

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
#include <fall_n/kin.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/ProblemLaw.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/ContinuumProblem.hh>
#include <fall_n/mat/LinearSolver.hh>
#include <fall_n/mat/Newton.hh>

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

struct ToyState {
    Eigen::Vector2d q = Eigen::Vector2d::Zero();
};

class ToyLaw {
public:
    using space_type = fall_n::mat::Solid3D;
    using strain_type = fall_n::mat::Strain<6>;
    using stress_type = fall_n::mat::Stress<6>;
    using tangent_type = fall_n::mat::TangentMatrix<strain_type, stress_type>;
    using state_type = ToyState;
    using variables_type = ToyState;
    using measures_type = fall_n::kin::Measures<3>;

    // The response in one call: at the carrier of a point when the cause has it, and at the
    // strain otherwise.
    LawStatus respond(const LawInput<ToyLaw>& in, LawOutput<ToyLaw>& out) const
    {
        out.variables = in.variables;
        if (in.measures != nullptr) {
            out.stress = stress(*in.measures, in.variables);
            commit(out.variables, *in.measures);
        } else {
            out.stress = stress(in.strain, in.variables);
            commit(out.variables, in.strain);
        }
        if (out.tangent != nullptr) {
            *out.tangent = has_constant_tangent();
        }
        return LawStatus::solved;
    }

    [[nodiscard]] stress_type stress(const strain_type& k) const
    {
        return small_strain_stress(k, embedded_state_);
    }

    [[nodiscard]] tangent_type tangent(const strain_type&) const { return has_constant_tangent(); }

    void commit(const strain_type& k) { commit(embedded_state_, k); }

    [[nodiscard]] const state_type& state() const { return embedded_state_; }

    [[nodiscard]] stress_type stress(const strain_type& k, const state_type& alpha) const
    {
        return small_strain_stress(k, alpha);
    }

    [[nodiscard]] tangent_type tangent(const strain_type&, const state_type&) const
    {
        return has_constant_tangent();
    }

    void commit(state_type& alpha, const strain_type& k) const
    {
        alpha.q[0] = 0.5 * k.components()(0);
        alpha.q[1] = 0.25 * k.components()(1);
    }

    [[nodiscard]] stress_type stress(const fall_n::kin::Measures<3>& kin) const
    {
        return finite_strain_stress(kin, embedded_state_);
    }

    [[nodiscard]] tangent_type tangent(const fall_n::kin::Measures<3>&) const
    {
        return has_constant_tangent();
    }

    [[nodiscard]] stress_type stress(const fall_n::kin::Measures<3>& kin,
                                     const state_type& alpha) const
    {
        return finite_strain_stress(kin, alpha);
    }

    [[nodiscard]] tangent_type tangent(const fall_n::kin::Measures<3>&, const state_type&) const
    {
        return has_constant_tangent();
    }

    void commit(state_type& alpha, const fall_n::kin::Measures<3>& kin) const
    {
        alpha.q[0] = 0.5 * kin.green_lagrange.voigt_engineering()(0);
        alpha.q[1] = 0.25 * (kin.detF - 1.0);
    }

private:
    [[nodiscard]] static tangent_type has_constant_tangent()
    {
        tangent_type C = tangent_type::Zero();
        C(0, 0) = axial_modulus;
        C(1, 1) = volumetric_modulus;
        C(3, 3) = shear_modulus;
        return C;
    }

    [[nodiscard]] static stress_type small_strain_stress(const strain_type& k,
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

    [[nodiscard]] static stress_type finite_strain_stress(const fall_n::kin::Measures<3>& kin,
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

static_assert(Law<ToyLaw>);
static_assert(InelasticLaw<ToyLaw>);
static_assert(DrivenLaw<ToyLaw>);
static_assert(DeformationLaw<ToyLaw>);
static_assert(DrivenDeformationLaw<ToyLaw>);

struct ToyProblem {
    using unknown_type = Eigen::Vector2d;
    using residual_type = Eigen::Vector2d;
    using jacobian_type = Eigen::Matrix2d;

    template <typename LawType>
    using context_type = ProblemContext<LawType, Eigen::Vector2d>;

    template <typename LawType>
    using result_type = Response<LawType>;

    template <typename LawType>
    [[nodiscard]] context_type<LawType>
    make_context(const LawType&,
                 const fall_n::kin::Measures<LawType::space_type::dim>& kin,
                 const typename LawType::state_type& alpha) const
    {
        context_type<LawType> context{};
        context.measures = kin;
        context.committed_state = alpha;
        context.trial_state << 0.5 * kin.green_lagrange.voigt_engineering()(0),
            0.25 * (kin.detF - 1.0);
        return context;
    }

    template <typename LawType>
    [[nodiscard]] unknown_type initial_guess(const LawType&,
                                             const context_type<LawType>& context) const
    {
        return context.committed_state.q;
    }

    template <typename LawType>
    [[nodiscard]] residual_type residual(const LawType&,
                                         const context_type<LawType>& context,
                                         const unknown_type& unknown) const
    {
        return unknown - context.trial_state;
    }

    template <typename LawType>
    [[nodiscard]] jacobian_type
    jacobian(const LawType&, const context_type<LawType>&, const unknown_type&) const
    {
        return jacobian_type::Identity();
    }

    [[nodiscard]] double residual_norm(const residual_type& residual) const
    {
        return residual.norm();
    }

    template <typename LawType>
    [[nodiscard]] bool is_inelastic(const LawType&, const context_type<LawType>& context) const
    {
        return context.measures.is_finite_strain() && context.trial_state.norm() > 1e-14;
    }

    template <typename LawType>
    [[nodiscard]] result_type<LawType> elastic_result(const LawType& relation,
                                                      const context_type<LawType>& context) const
    {
        return {relation.stress(context.measures, context.committed_state),
                relation.tangent(context.measures, context.committed_state),
                context.committed_state, false};
    }

    template <typename LawType>
    [[nodiscard]] result_type<LawType> finalize(const LawType& relation,
                                                const context_type<LawType>& context,
                                                const unknown_type& unknown) const
    {
        auto alpha_next = context.committed_state;
        alpha_next.q = unknown;
        return {relation.stress(context.measures, alpha_next),
                relation.tangent(context.measures, alpha_next), alpha_next, true};
    }
};

static_assert(ContinuumProblem<ToyProblem, ToyLaw>);

struct SingleStepSolver {
    template <typename Problem, typename LawType, typename Context>
    [[nodiscard]] auto
    solve(const Problem& problem, const LawType& relation, const Context& context) const
        -> PointReport<typename Problem::unknown_type>
    {
        using Unknown = typename Problem::unknown_type;

        Unknown unknown = problem.initial_guess(relation, context);
        const auto residual = problem.residual(relation, context, unknown);
        const auto jacobian = problem.jacobian(relation, context, unknown);
        const auto delta = DirectSolver{}.solve(jacobian, residual);

        detail::advance(unknown, delta);
        unknown = detail::project(problem, unknown);

        const auto final_residual = problem.residual(relation, context, unknown);
        return {unknown, problem.residual_norm(final_residual) < 1e-12, 1,
                problem.residual_norm(final_residual)};
    }
};

template <typename Problem, typename LawType>
concept SingleStepSolvable = ProblemSolver<SingleStepSolver,
                                           Problem,
                                           LawType,
                                           typename Problem::template context_type<LawType>>;

static_assert(SingleStepSolvable<ToyProblem, ToyLaw>);

struct TrackingSolver {
    bool* called{nullptr};

    template <typename Problem, typename LawType, typename Context>
    [[nodiscard]] auto solve(const Problem&, const LawType&, const Context&) const
        -> PointReport<typename Problem::unknown_type>
    {
        if (called != nullptr) {
            *called = true;
        }
        return {};
    }
};

// The toy law answered through its local problem and Newton.
using ToySolvedLaw = ProblemLaw<ToyLaw, ToyProblem, Newton<12>>;
static_assert(ConstitutiveLaw<ToyLaw> && ConstitutiveLaw<ToySolvedLaw>);

[[nodiscard]] fall_n::kin::Measures<3> finite_kinematics()
{
    fall_n::math::Tensor2<3> F;
    F(0, 0) = 1.08;
    F(0, 1) = 0.03;
    F(0, 2) = -0.01;
    F(1, 0) = 0.01;
    F(1, 1) = 0.97;
    F(1, 2) = 0.02;
    F(2, 0) = -0.02;
    F(2, 1) = 0.01;
    F(2, 2) = 1.05;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();
    return fall_n::kin::make_measures<fall_n::kin::TotalLagrangian>(gp);
}

} // namespace

TEST_CASE("Newton local solver integrates the finite-strain toy problem")
{
    using Algorithm = ProblemIntegrator<ToyProblem, Newton<12>>;

    ToyLaw relation{};
    const auto kin = finite_kinematics();
    ToyState alpha{};

    const auto result = Algorithm{}.integrate(relation, kin, alpha);

    const Eigen::Vector2d expected_state{0.5 * kin.green_lagrange.voigt_engineering()(0),
                                         0.25 * (kin.detF - 1.0)};
    const auto expected_stress = relation.stress(kin, result.state);
    const auto expected_tangent = relation.tangent(kin, result.state);

    CHECK(result.inelastic);
    CHECK(max_abs_diff(result.state.q, expected_state) < 1e-12);
    CHECK(max_abs_diff(result.stress.components(), expected_stress.components()) < 1e-12);
    CHECK(max_matrix_diff(result.tangent, expected_tangent) < 1e-12);
}

TEST_CASE("direct single-step solver matches Newton")
{
    using NewtonAlgorithm = ProblemIntegrator<ToyProblem, Newton<12>>;
    using DirectAlgorithm = ProblemIntegrator<ToyProblem, SingleStepSolver>;

    ToyLaw relation{};
    const auto kin = finite_kinematics();
    ToyState alpha{};

    const auto newton_result = NewtonAlgorithm{}.integrate(relation, kin, alpha);
    const auto direct_result = DirectAlgorithm{}.integrate(relation, kin, alpha);

    CHECK(max_abs_diff(newton_result.state.q, direct_result.state.q) < 1e-12);
    CHECK(max_abs_diff(newton_result.stress.components(), direct_result.stress.components()) <
          1e-12);
    CHECK(max_matrix_diff(newton_result.tangent, direct_result.tangent) < 1e-12);
}

TEST_CASE("elastic step skips the local solver")
{
    using Algorithm = ProblemIntegrator<ToyProblem, TrackingSolver>;

    ToyLaw relation{};
    ToyState alpha{};

    fall_n::kin::Evaluation<3> gp;
    gp.F = fall_n::math::Tensor2<3>::identity();
    gp.detF = 1.0;
    gp.strain = Eigen::Matrix<double, 6, 1>::Zero();
    const auto kin = fall_n::kin::make_measures<fall_n::kin::SmallStrain>(gp);

    bool solver_called = false;
    Algorithm algorithm{ToyProblem{}, TrackingSolver{&solver_called}};

    const auto result = algorithm.integrate(relation, kin, alpha);

    CHECK(!solver_called);
    CHECK(!result.inelastic);
    CHECK(max_abs_diff(result.state.q, alpha.q) < 1e-14);
}

TEST_CASE("a point of the law answered through its local problem")
{
    auto material = fall_n::Material{ToySolvedLaw{ToyLaw{}}}.point();

    const auto kin = finite_kinematics();
    const auto state_before = material.strain().components();

    const auto stress_before = material.stress(kin);
    const auto predicted_state = material.strain().components();
    REQUIRE(material.commit(kin) == LawStatus::solved);
    const auto stress_after = material.stress(kin);

    const Eigen::Vector2d expected_state{0.5 * kin.green_lagrange.voigt_engineering()(0),
                                         0.25 * (kin.detF - 1.0)};

    CHECK(material.tangent(kin).rows() == 6);
    CHECK(material.tangent(kin).cols() == 6);
    CHECK(max_abs_diff(state_before, predicted_state) < 1e-14);
    CHECK(max_abs_diff(material.strain().components(), kin.active_strain_voigt()) < 1e-12);
    CHECK(max_abs_diff(material.variables().as<ToyState>().q, expected_state) < 1e-12);

    // The stress is the one of the law at the variables that the problem finds.
    ToyState solved;
    solved.q = expected_state;
    const auto expected_stress = ToyLaw{}.stress(kin, solved);
    CHECK(max_abs_diff(stress_before.components(), expected_stress.components()) < 1e-12);
    CHECK(max_abs_diff(stress_after.components(), expected_stress.components()) < 1e-12);

    // At a strain alone there is no carrier to pose the problem on, and the law answers.
    const auto plain = fall_n::Material{ToyLaw{}}.point();
    const auto direct = fall_n::Material{ToySolvedLaw{ToyLaw{}}}.point();
    Strain<6> k;
    k.set_components(kin.active_strain_voigt());
    const auto by_problem = direct.stress(k);
    const auto by_law = plain.stress(k);
    CHECK(max_abs_diff(by_problem.components(), by_law.components()) == 0.0);
}
