// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the decomposed plasticity architecture mat::Plasticity<Space, CriterionPolicy,
// HardeningPolicy, FlowPolicy>: the building blocks, return mapping and consistent tangent, the
// J2 aliases, the compile-time customization points, type erasure, the external
// algorithmic-state path and the generic local nonlinear solver. Pure material-level tests.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <utility>

#include "check.hh"
#include "doctest.h"
#include "law_point.hh"

// Building blocks (directly)
#include <fall_n/mat/YieldCriterion.hh>
#include <fall_n/mat/VonMises.hh>
#include <fall_n/mat/LinearIsotropicHardening.hh>
#include <fall_n/mat/AssociatedFlow.hh>

// Composed relation
#include <fall_n/mat/Plasticity.hh>

// J2 aliases (J2Plasticity, J2Variables)

// Type-erasure + strategies
#include <fall_n/Material.hh>
#include <fall_n/mat/LinearSolver.hh>
#include <fall_n/mat/StepControl.hh>
#include <fall_n/mat/PointProblem.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/mat/ConsistencyProblem.hh>
#include <fall_n/Error.hh>

// ─── Helpers ─────────────────────────────────────────────────────────────────

template <typename D1, typename D2>
bool approx_equal(const Eigen::MatrixBase<D1>& a,
                  const Eigen::MatrixBase<D2>& b,
                  double tol = 1e-10)
{
    return (a - b).norm() < tol;
}

template <int OffsetMilliUnits>
struct OffsetYieldFunction {
    static constexpr bool has_unit_slopes = true;

    template <std::size_t N, typename Criterion, typename Hardening>
    [[nodiscard]] double value(const Criterion& yield,
                               const fall_n::mat::ElasticTrial<N>& trial,
                               const Hardening& hardening,
                               const typename Hardening::variables_type& state) const
    {
        return fall_n::mat::EquivalentYield{}.value(yield, trial, hardening, state) -
               static_cast<double>(OffsetMilliUnits) * 1.0e-3;
    }
};

struct HalfStepReturn {
    template <typename LawType>
    [[nodiscard]] auto integrate(const LawType& relation,
                                 const typename LawType::vector_type& total_strain,
                                 const typename LawType::variables_type& alpha) const ->
        typename LawType::response_type
    {
        auto trial = relation.elastic_predictor(total_strain, alpha);
        auto eff = relation.effective_trial(trial, alpha);
        const double f_trial = relation.yield_value(eff, alpha);

        if (f_trial <= 0.0) {
            return relation.elastic_response(trial, alpha);
        }

        const double H_mod = relation.hardening_modulus(alpha);
        const double delta_gamma = 0.5 * relation.consistency_increment(f_trial, H_mod);
        const auto n_hat = relation.flow_direction(eff);

        typename LawType::response_type out{};
        out.stress = relation.corrected_stress(trial, delta_gamma, n_hat);
        out.tangent = relation.consistent_tangent(eff, delta_gamma, H_mod, n_hat);
        out.variables = relation.evolve_variables(alpha, delta_gamma, n_hat);
        out.plastic = true;
        return out;
    }
};

template <int OffsetMilliUnits>
struct OffsetResidual {
    template <typename LawType>
    [[nodiscard]] double value(const LawType& relation,
                               const typename LawType::trial_type& trial,
                               const typename LawType::variables_type& alpha,
                               double delta_gamma,
                               const typename LawType::vector_type& flow_direction) const
    {
        return fall_n::mat::YieldResidual{}.value(relation, trial, alpha, delta_gamma,
                                                  flow_direction) -
               static_cast<double>(OffsetMilliUnits) * 1.0e-3;
    }
};

struct DummyLaw {};

struct HalfStepControl {
    template <typename Problem, typename LawType, typename Context>
    [[nodiscard]] auto compute(const Problem&,
                               const LawType&,
                               const Context&,
                               const typename Problem::unknown_type&,
                               const typename Problem::unknown_type& delta_unknown,
                               double) const -> typename Problem::unknown_type
    {
        return 0.5 * delta_unknown;
    }
};

struct AffineProblem {
    using unknown_type = Eigen::Vector2d;
    using residual_type = Eigen::Vector2d;
    using jacobian_type = Eigen::Matrix2d;

    struct Context {
        Eigen::Vector2d rhs{Eigen::Vector2d::Zero()};
    };
    using context_type = Context;

    [[nodiscard]] unknown_type initial_guess(const DummyLaw&, const context_type&) const
    {
        return unknown_type::Zero();
    }

    [[nodiscard]] residual_type
    residual(const DummyLaw&, const context_type& context, const unknown_type& x) const
    {
        residual_type r;
        r[0] = x[0] + x[1] - context.rhs[0];
        r[1] = x[0] - x[1] - context.rhs[1];
        return r;
    }

    [[nodiscard]] jacobian_type
    jacobian(const DummyLaw&, const context_type&, const unknown_type&) const
    {
        jacobian_type J;
        // clang-format off: one matrix row per line
        J << 1.0, 1.0,
             1.0, -1.0;
        // clang-format on
        return J;
    }

    [[nodiscard]] double residual_norm(const residual_type& r) const { return r.norm(); }
};

// ─── VonMises yield criterion ────────────────────────────────────────────────

TEST_CASE("von Mises yield criterion")
{
    fall_n::mat::VonMises vm;

    // Build a mat::ElasticTrial manually: uniaxial stress σ = [σ_11, 0, 0, 0, 0, 0]
    fall_n::mat::ElasticTrial<6> trial;
    double sigma_11 = 300.0;
    trial.stress = (Eigen::Vector<double, 6>() << sigma_11, 0, 0, 0, 0, 0).finished();
    trial.deviatoric = trial.stress;
    double p = sigma_11 / 3.0;
    trial.deviatoric[0] -= p;
    trial.deviatoric[1] -= p;
    trial.deviatoric[2] -= p;
    trial.hydrostatic = p;

    // Voigt norm: ||s||² = s₁² + s₂² + s₃² (no shear)
    double s_norm = std::sqrt(trial.deviatoric[0] * trial.deviatoric[0] +
                              trial.deviatoric[1] * trial.deviatoric[1] +
                              trial.deviatoric[2] * trial.deviatoric[2]);
    trial.deviatoric_norm = s_norm;

    // Equivalent stress: σ_eq = √(3/2) ||s|| = |σ_11| for uniaxial
    double q = vm.equivalent_stress(trial);
    CHECK(std::abs(q - sigma_11) < 1e-10);

    // Gradient: n̂ = s / ||s|| is a unit vector
    auto n = vm.gradient(trial);
    double n_norm = n.norm();
    CHECK(std::abs(n_norm - 1.0) < 1e-10);

    // Zero stress → zero gradient (no crash)
    fall_n::mat::ElasticTrial<6> trial_zero{};
    auto n_zero = vm.gradient(trial_zero);
    CHECK(n_zero.norm() < 1e-30);
}

// ─── LinearIsotropicHardening ────────────────────────────────────────────────

TEST_CASE("linear isotropic hardening")
{
    double sigma_y0 = 250.0;
    double H = 10.0;
    fall_n::mat::LinearIsotropicHardening hard{sigma_y0, H};

    // Initial state (zero plastic strain): yield stress σ_y0 and modulus H
    fall_n::mat::IsotropicVariables state{};
    CHECK(std::abs(hard.yield_stress(state) - sigma_y0) < 1e-15);
    CHECK(std::abs(hard.modulus(state) - H) < 1e-15);

    // Evolve with Δγ = 0.1
    double delta_gamma = 0.1;
    auto state2 = hard.evolve(state, delta_gamma);
    double alpha_ref = std::sqrt(2.0 / 3.0) * delta_gamma;
    double expected_sigma_y = sigma_y0 + H * alpha_ref;

    CHECK(std::abs(state2.eps_bar_p - alpha_ref) < 1e-15);
    CHECK(std::abs(hard.yield_stress(state2) - expected_sigma_y) < 1e-12);

    // evolve does not mutate the source state (functional style)
    CHECK(std::abs(state.eps_bar_p) < 1e-30);
}

// ─── AssociatedFlow delegates to yield gradient ──────────────────────────────

TEST_CASE("associated flow direction equals the yield gradient")
{
    fall_n::mat::VonMises vm;
    fall_n::mat::AssociatedFlow flow;

    // Some arbitrary trial state
    fall_n::mat::ElasticTrial<6> trial;
    trial.stress = (Eigen::Vector<double, 6>() << 200, -50, -50, 30, 0, 10).finished();
    trial.deviatoric = trial.stress;
    double p = (trial.stress[0] + trial.stress[1] + trial.stress[2]) / 3.0;
    trial.deviatoric[0] -= p;
    trial.deviatoric[1] -= p;
    trial.deviatoric[2] -= p;
    trial.deviatoric_norm = std::sqrt(trial.deviatoric[0] * trial.deviatoric[0] +
                                      trial.deviatoric[1] * trial.deviatoric[1] +
                                      trial.deviatoric[2] * trial.deviatoric[2] +
                                      2.0 * (trial.deviatoric[3] * trial.deviatoric[3] +
                                             trial.deviatoric[4] * trial.deviatoric[4] +
                                             trial.deviatoric[5] * trial.deviatoric[5]));
    trial.hydrostatic = p;

    auto n_yield = vm.gradient(trial);
    auto n_flow = flow.direction(vm, trial);

    CHECK(approx_equal(n_yield, n_flow));
}

// ─── mat::Plasticity — full return mapping ───────────────────────────────────────────────────────

TEST_CASE("plasticity relation return mapping and consistent tangent")
{
    using PlRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;

    fall_n::test::LawPoint rel{PlRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};

    // Elastic regime: the tangent equals the elastic tangent below yield.
    fall_n::mat::Strain<6> eps_small;
    eps_small.set_strain((Eigen::Vector<double, 6>() << 1e-6, -3e-7, -3e-7, 0, 0, 0).finished());

    (void)rel.stress(eps_small); // populate cache
    auto C_e = rel.law().elastic_tangent();
    auto C_t = rel.tangent(eps_small);
    CHECK(approx_equal(C_t, C_e, 1e-6));

    // Plastic regime: the consistent tangent differs from the elastic one.
    fall_n::mat::Strain<6> eps_large;
    eps_large.set_strain((Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    (void)rel.stress(eps_large); // populate cache
    auto C_ep = rel.tangent(eps_large);
    double diff = (C_ep - C_e).norm();
    CHECK(diff > 1e-6);

    // update (commit) evolves the internal variables: ε̄^p starts at zero and grows.
    CHECK(rel.variables().eps_bar_p() < 1e-30);

    rel.commit(eps_large);
    double eps_bar_p = rel.variables().eps_bar_p();
    CHECK(eps_bar_p > 1e-6);

    // The yield stress increases with hardening.
    double sy_now = rel.law().yield_stress(rel.variables());
    double sy_init = rel.law().initial_yield_stress();
    CHECK(sy_now > sy_init);

    // Component accessors
    [[maybe_unused]] const auto& yf = rel.law().yield_criterion();
    [[maybe_unused]] const auto& hl = rel.law().hardening();
    [[maybe_unused]] const auto& fr = rel.law().flow();
    CHECK(rel.law().young_modulus() == 200.0);
    CHECK(rel.law().poisson_ratio() == 0.3);
}

// ─── mat::J2Plasticity alias ──────────────────────────────────────────────

TEST_CASE("J2 aliases match the composed plasticity relation")
{
    // Alias construction: J2Plasticity<Solid3D>{{.E, .nu, .sigma_y, .H}}
    fall_n::test::LawPoint alias_relation{fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>{
        {.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};

    // Explicit composition
    fall_n::test::LawPoint composed{
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>{
            {.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};

    // Both must produce identical stress and tangent
    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_alias = alias_relation.stress(eps);
    auto sigma_composed = composed.stress(eps);

    CHECK(approx_equal(sigma_alias.components(), sigma_composed.components()));

    auto C_alias = alias_relation.tangent(eps);
    auto composed_tangent = composed.tangent(eps);
    CHECK(approx_equal(C_alias, composed_tangent));

    // A second relation of the alias gives the same stress
    fall_n::test::LawPoint mat{fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>{
        {.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    auto instance_stress = mat.stress(eps);
    CHECK(approx_equal(instance_stress.components(), sigma_composed.components()));

    // J2Variables alias accessors
    fall_n::mat::J2Variables<6> iv;
    iv.plastic_strain = Eigen::Vector<double, 6>::Ones() * 0.001;
    iv.hardening.eps_bar_p = 0.05;
    CHECK(std::abs(iv.eps_bar_p() - 0.05) < 1e-15);
    CHECK(std::abs(iv.eps_p()[0] - 0.001) < 1e-15);
}

// ─── Orthogonal composition — different hardening parameters ─────────────────

TEST_CASE("same yield criterion with different hardening gives different responses")
{
    using Rel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;

    // Same elastic + yield, different hardening
    fall_n::test::LawPoint soft{
        Rel{200.0, 0.3, fall_n::mat::LinearIsotropicHardening{0.250, 0.0}}}; // perfect plasticity
    fall_n::test::LawPoint hard{
        Rel{200.0, 0.3, fall_n::mat::LinearIsotropicHardening{0.250, 100.0}}}; // strong hardening

    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_soft = soft.stress(eps);
    auto sigma_hard = hard.stress(eps);

    double diff = (sigma_hard.components() - sigma_soft.components()).norm();
    CHECK(diff > 1e-6);

    // With strong hardening, stress must be larger (more resistance)
    // Compare von Mises equivalent
    double q_soft = sigma_soft.components().head<3>().sum() / 3.0;
    double q_hard = sigma_hard.components().head<3>().sum() / 3.0;
    // Since uniaxial-like loading, σ₁₁ should be larger for harder material
    CHECK(sigma_hard[0] > sigma_soft[0]);
    (void)q_soft;
    (void)q_hard;

    // Consistent tangent must also differ
    auto C_soft = soft.tangent(eps);
    auto C_hard = hard.tangent(eps);
    double tangent_diff = (C_hard - C_soft).norm();
    CHECK(tangent_diff > 1e-6);
}

// ─── YieldFunction customization point ──────────────────────────────────────

TEST_CASE("a custom yield function changes the response")
{
    using StandardRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    using ShiftedRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow,
                                OffsetYieldFunction<50>>;

    static_assert(fall_n::mat::YieldFunction<fall_n::mat::EquivalentYield, 6, fall_n::mat::VonMises,
                                             fall_n::mat::LinearIsotropicHardening>);
    static_assert(fall_n::mat::YieldFunction<OffsetYieldFunction<50>, 6, fall_n::mat::VonMises,
                                             fall_n::mat::LinearIsotropicHardening>);

    fall_n::test::LawPoint standard{
        StandardRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    fall_n::test::LawPoint shifted{
        ShiftedRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>() << 0.0013, -0.00039, -0.00039, 0, 0, 0).finished());

    auto sigma_standard = standard.stress(eps);
    auto sigma_shifted = shifted.stress(eps);
    auto C_base = standard.tangent(eps);
    auto C_shift = shifted.tangent(eps);

    const double stress_diff = (sigma_standard.components() - sigma_shifted.components()).norm();
    const double tangent_diff = (C_base - C_shift).norm();

    // The shifted yield function changes the overstress and the yielding.
    CHECK(stress_diff > 1e-6);
    CHECK(tangent_diff > 1e-6);

    [[maybe_unused]] const auto& yf = shifted.law().yield();
}

// ─── ReturnAlgorithm customization point ────────────────────────────────────

TEST_CASE("a custom return algorithm changes the response")
{
    using StandardRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    using HalfStepRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow,
                                fall_n::mat::EquivalentYield, HalfStepReturn>;

    static_assert(fall_n::mat::ReturnMapping<fall_n::mat::RadialReturn, StandardRel>);
    static_assert(fall_n::mat::ReturnMapping<HalfStepReturn, HalfStepRel>);

    fall_n::test::LawPoint standard{
        StandardRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    fall_n::test::LawPoint half_step{
        HalfStepRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_standard = standard.stress(eps);
    auto sigma_half_step = half_step.stress(eps);
    auto C_base = standard.tangent(eps);
    auto C_half_step = half_step.tangent(eps);

    const double stress_diff = (sigma_standard.components() - sigma_half_step.components()).norm();
    const double tangent_diff = (C_base - C_half_step).norm();

    // The half-step correction changes the stress and the algorithmic tangent.
    CHECK(stress_diff > 1e-6);
    CHECK(tangent_diff > 1e-6);

    [[maybe_unused]] const auto& ra = half_step.law().return_mapping();
}

// ─── Type-erasure integration ────────────────────────────────────────────────

TEST_CASE("plasticity relation through Material type erasure")
{
    // Explicit mat::Plasticity spelling
    using PlRel = fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                          fall_n::mat::LinearIsotropicHardening>;

    // The erased material and one of its points
    const fall_n::Material material{PlRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    auto mat = material.point();

    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma = mat.stress(eps);

    // Compare with the J2Plasticity<Solid3D> alias
    const auto mat_j2 = fall_n::Material{fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>{
                                             {.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}}
                            .point();
    auto sigma_j2 = mat_j2.stress(eps);

    CHECK(approx_equal(sigma.components(), sigma_j2.components()));

    // Commit and verify self-consistency: re-evaluating at the same
    // purely-normal strain must return the same corrected stress
    // (return-mapping idempotent when Ce·n̂ = 2G·n̂ for normal strains).
    mat.commit(eps);
    auto sigma_after = mat.stress(eps);
    double diff = (sigma_after.components() - sigma.components()).norm();
    CHECK(diff < 1e-10);

    // Verify that internal state actually evolved: compare the committed
    // point vs a fresh one at a NON-PROPORTIONAL strain (for proportional
    // loading + linear hardening the return-mapping is path-independent).
    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain((Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0, 0, 0).finished());
    const auto mat_fresh = material.point();
    auto sigma_committed = mat.stress(eps_np);
    auto sigma_fresh_val = mat_fresh.stress(eps_np);
    double state_diff = (sigma_committed.components() - sigma_fresh_val.components()).norm();
    CHECK(state_diff > 1e-10);

    // Two points of one material share the law and each keeps its own history: they evolve
    // independently after divergent commits.
    auto mat_a = material.point();
    auto mat_b = material.point();

    // Before any commit, they must agree
    auto sigma_a0 = mat_a.stress(eps);
    auto sigma_b0 = mat_b.stress(eps);
    CHECK(approx_equal(sigma_a0.components(), sigma_b0.components()));

    // Commit a at eps, b at a larger strain
    mat_a.commit(eps);
    fall_n::mat::Strain<6> eps2;
    eps2.set_strain((Eigen::Vector<double, 6>() << 0.02, -0.006, -0.006, 0, 0, 0).finished());
    mat_b.commit(eps2);

    // After divergent commits they differ at any common probe
    auto sigma_a1 = mat_a.stress(eps);
    auto sigma_b1 = mat_b.stress(eps);
    double clone_diff = (sigma_b1.components() - sigma_a1.components()).norm();
    CHECK(clone_diff > 1e-10);

    // A copy of a point is an independent state with the history of its source.
    auto copy_a = mat_a;
    copy_a.commit(eps2);
    const auto sigma_a2 = mat_a.stress(eps);
    const auto sigma_copy = copy_a.stress(eps);
    CHECK(approx_equal(sigma_a2.components(), sigma_a1.components()));
    CHECK((sigma_copy.components() - sigma_a1.components()).norm() > 1e-10);
}

// ─── External algorithmic-state path ────────────────────────────────────────

TEST_CASE("external algorithmic state path")
{
    using PlRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;

    static_assert(fall_n::mat::ConstitutiveLaw<PlRel>);

    fall_n::test::LawPoint rel{PlRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    typename PlRel::variables_type alpha{};

    fall_n::mat::Strain<6> eps_large;
    eps_large.set_strain((Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    // Commit through the external-state path only.
    rel.commit(alpha, eps_large);

    // The external state evolves; the relation-owned state stays untouched.
    CHECK(alpha.eps_bar_p() > 1e-6);
    CHECK(rel.variables().eps_bar_p() < 1e-30);

    // A point of the material stores the internal variables; the law that the points share
    // holds none of them.
    const fall_n::Material material{PlRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    auto site = material.point();
    site.commit(eps_large);

    CHECK(site.variables().as<typename PlRel::variables_type>().eps_bar_p() > 1e-6);

    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain((Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0, 0, 0).finished());

    auto sigma_site = site.stress(eps_np);
    const auto fresh_site = material.point();
    auto sigma_fresh = fresh_site.stress(eps_np);

    // The state of the point affects the subsequent response.
    double diff = (sigma_site.components() - sigma_fresh.components()).norm();
    CHECK(diff > 1e-10);
}

// ─── Concept verification at compile time ────────────────────────────────────

TEST_CASE("plasticity building blocks satisfy their concepts")
{
    // These are compile-time checks — if we get here, they passed.
    static_assert(fall_n::mat::YieldCriterion<fall_n::mat::VonMises, 6>);
    static_assert(fall_n::mat::YieldCriterion<fall_n::mat::VonMises, 3>);
    static_assert(fall_n::mat::YieldCriterion<fall_n::mat::VonMises, 1>);
    static_assert(fall_n::mat::YieldFunction<fall_n::mat::EquivalentYield, 6, fall_n::mat::VonMises,
                                             fall_n::mat::LinearIsotropicHardening>);

    static_assert(fall_n::mat::HardeningLaw<fall_n::mat::LinearIsotropicHardening>);

    static_assert(fall_n::mat::FlowRule<fall_n::mat::AssociatedFlow, 6, fall_n::mat::VonMises>);
    static_assert(fall_n::mat::FlowRule<fall_n::mat::AssociatedFlow, 3, fall_n::mat::VonMises>);
    static_assert(fall_n::mat::FlowRule<fall_n::mat::AssociatedFlow, 1, fall_n::mat::VonMises>);

    using J2Solid =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    static_assert(fall_n::mat::ConstitutiveLaw<J2Solid>);
    static_assert(fall_n::mat::ReturnMapping<fall_n::mat::RadialReturn, J2Solid>);
    static_assert(fall_n::mat::ConsistencyResidual<fall_n::mat::YieldResidual, J2Solid>);
    static_assert(fall_n::mat::ConsistencyJacobian<fall_n::mat::AnalyticJacobian,
                                                   fall_n::mat::YieldResidual, J2Solid>);
    static_assert(fall_n::mat::ConsistencyJacobian<fall_n::mat::FdJacobian<>,
                                                   fall_n::mat::YieldResidual, J2Solid>);
    static_assert(
        fall_n::mat::PointProblem<fall_n::mat::ConsistencyProblem<>, J2Solid,
                                  fall_n::mat::ConsistencyProblem<>::context_type<J2Solid>>);
    static_assert(fall_n::mat::PointProblem<AffineProblem, DummyLaw, AffineProblem::context_type>);
    static_assert(fall_n::mat::ProblemSolver<fall_n::mat::Newton<>, AffineProblem, DummyLaw,
                                             AffineProblem::context_type>);
    static_assert(fall_n::mat::LinearSolver<fall_n::mat::DirectSolver, Eigen::Vector2d,
                                            Eigen::Matrix2d, Eigen::Vector2d>);
    static_assert(fall_n::mat::StepControl<fall_n::mat::FullStep, AffineProblem, DummyLaw,
                                           AffineProblem::context_type>);
    static_assert(fall_n::mat::StepControl<fall_n::mat::Backtracking<>, AffineProblem, DummyLaw,
                                           AffineProblem::context_type>);
    static_assert(fall_n::mat::StepControl<HalfStepControl, AffineProblem, DummyLaw,
                                           AffineProblem::context_type>);

    using J2Uniaxial =
        fall_n::mat::Plasticity<fall_n::mat::Uniaxial, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    static_assert(fall_n::mat::ConstitutiveLaw<J2Uniaxial>);
}

TEST_CASE("Newton consistency algorithms match the standard radial return")
{
    using StandardRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    using NewtonRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow,
                                fall_n::mat::EquivalentYield, fall_n::mat::NewtonReturn<>>;
    using NewtonFDRel = fall_n::mat::Plasticity<
        fall_n::mat::Solid3D, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow, fall_n::mat::EquivalentYield,
        fall_n::mat::NewtonReturn<fall_n::mat::YieldResidual, fall_n::mat::FdJacobian<>>>;
    using GenericLocalRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow,
                                fall_n::mat::EquivalentYield, fall_n::mat::ProblemReturn<>>;

    static_assert(fall_n::mat::ReturnMapping<fall_n::mat::NewtonReturn<>, NewtonRel>);
    static_assert(fall_n::mat::ReturnMapping<
                  fall_n::mat::NewtonReturn<fall_n::mat::YieldResidual, fall_n::mat::FdJacobian<>>,
                  NewtonFDRel>);
    static_assert(fall_n::mat::ReturnMapping<fall_n::mat::ProblemReturn<>, GenericLocalRel>);

    fall_n::test::LawPoint standard{
        StandardRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    fall_n::test::LawPoint newton{NewtonRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    fall_n::test::LawPoint newton_fd{
        NewtonFDRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    fall_n::test::LawPoint generic_local{
        GenericLocalRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_standard = standard.stress(eps);
    auto sigma_newton = newton.stress(eps);
    auto sigma_newton_fd = newton_fd.stress(eps);
    auto sigma_local = generic_local.stress(eps);

    auto C_base = standard.tangent(eps);
    auto C_newton = newton.tangent(eps);
    auto C_newton_fd = newton_fd.tangent(eps);
    auto C_local = generic_local.tangent(eps);

    const double stress_err = (sigma_standard.components() - sigma_newton.components()).norm();
    const double stress_fd_err =
        (sigma_standard.components() - sigma_newton_fd.components()).norm();
    const double stress_local_err = (sigma_standard.components() - sigma_local.components()).norm();
    const double tangent_err = (C_base - C_newton).norm();
    const double tangent_fd_err = (C_base - C_newton_fd).norm();
    const double C_local_err = (C_base - C_local).norm();

    // Stress: Newton, finite-difference Jacobian and the generic local problem.
    CHECK(stress_err < 1e-9);
    CHECK(stress_fd_err < 1e-8);
    CHECK(stress_local_err < 1e-9);
    // Algorithmic tangent, same order.
    CHECK(tangent_err < 1e-8);
    CHECK(tangent_fd_err < 1e-6);
    CHECK(C_local_err < 1e-8);
}

TEST_CASE("uniaxial J2 is a uniaxial-stress law")
{
    using RadialRel = fall_n::mat::J2Plasticity<fall_n::mat::Uniaxial>;
    using NewtonRel =
        fall_n::mat::Plasticity<fall_n::mat::Uniaxial, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow,
                                fall_n::mat::EquivalentYield, fall_n::mat::NewtonReturn<>>;

    constexpr double E = 200000.0;
    constexpr double sigma_y = 250.0;
    constexpr double H = 20000.0;
    constexpr double eps_y = sigma_y / E;
    constexpr double E_t = E * H / (E + H);

    // Poisson's ratio does not enter, since the lateral strains are free.
    const RadialRel radial{{.E = E, .nu = 0.3, .sigma_y = sigma_y, .H = H}};
    const fall_n::test::LawPoint newton{NewtonRel{{.E = E, .nu = 0.3, .sigma_y = sigma_y, .H = H}}};
    CHECK(radial.elastic_tangent()(0, 0) == E);

    for (const double sign : {1.0, -1.0}) {
        fall_n::mat::Strain<1> eps;
        eps.set_components(sign * 3.0 * eps_y);

        RadialRel::variables_type alpha{};
        const NewtonRel::variables_type virgin{};
        const double sigma = fall_n::test::stress(radial, eps, alpha).components();
        const double sigma_newton = newton.stress(eps, virgin).components();

        // Bilinear response from the virgin state, the same for both returns.
        const double expected = sign * (sigma_y + E_t * 2.0 * eps_y);
        CHECK(sigma == doctest::Approx(expected).epsilon(1e-12));
        CHECK(sigma_newton == doctest::Approx(expected).epsilon(1e-12));

        // The returned stress lies on the updated yield surface, and the
        // axial plastic strain equals the equivalent plastic strain.
        fall_n::test::commit(radial, alpha, eps);
        CHECK(std::abs(sigma) == doctest::Approx(radial.yield_stress(alpha)).epsilon(1e-12));
        CHECK(sign * alpha.plastic_strain[0] == doctest::Approx(alpha.eps_bar_p()).epsilon(1e-12));

        // The committed strain is reproduced elastically.
        CHECK(fall_n::test::stress(radial, eps, alpha).components() ==
              doctest::Approx(sigma).epsilon(1e-12));
    }
}

TEST_CASE("a committed plastic step with shear is reproduced at its strain")
{
    using PlRel = fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>;
    const fall_n::test::LawPoint rel{
        PlRel{{.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 1000.0}}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 4.0e-3, -1.5e-3, -1.0e-3, 1.0e-3, 0.0, 5.0e-4).finished());

    PlRel::variables_type alpha{};
    const auto trial = rel.stress(eps, alpha);
    const Eigen::Vector<double, 6> sigma = trial.components();
    rel.commit(alpha, eps);
    const auto committed = rel.stress(eps, alpha);
    const Eigen::Vector<double, 6> sigma_committed = committed.components();

    // The total strain carries engineering shear, so the stored plastic
    // strain must as well for the committed state to reproduce the stress.
    CHECK((sigma_committed - sigma).norm() <= 1e-10 * sigma.norm());
}

TEST_CASE("a custom consistency residual changes the response")
{
    using NewtonRel =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow,
                                fall_n::mat::EquivalentYield, fall_n::mat::NewtonReturn<>>;

    using ShiftedResidualRel = fall_n::mat::Plasticity<
        fall_n::mat::Solid3D, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow, fall_n::mat::EquivalentYield,
        fall_n::mat::NewtonReturn<OffsetResidual<5>, fall_n::mat::FdJacobian<>>>;

    static_assert(fall_n::mat::ConsistencyResidual<OffsetResidual<5>, ShiftedResidualRel>);

    fall_n::test::LawPoint standard{
        NewtonRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};
    fall_n::test::LawPoint shifted{
        ShiftedResidualRel{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_standard = standard.stress(eps);
    auto sigma_shifted = shifted.stress(eps);
    auto C_base = standard.tangent(eps);
    auto C_shift = shifted.tangent(eps);

    const double stress_diff = (sigma_standard.components() - sigma_shifted.components()).norm();
    const double tangent_diff = (C_base - C_shift).norm();

    CHECK(stress_diff > 1e-6);
    CHECK(tangent_diff > 1e-6);
}

TEST_CASE("generic local Newton solver solves a fixed-size vector problem")
{
    static_assert(fall_n::mat::PointProblem<AffineProblem, DummyLaw, AffineProblem::context_type>);

    DummyLaw relation{};
    AffineProblem problem{};
    fall_n::mat::Newton<4> solver{};
    AffineProblem::context_type context;
    context.rhs << 3.0, 1.0;

    const auto result = solver.solve(problem, relation, context);

    // A well-posed 2x2 affine problem converges to (2, 1).
    REQUIRE(result.converged);
    CHECK(std::abs(result.solution[0] - 2.0) < 1e-12);
    CHECK(std::abs(result.solution[1] - 1.0) < 1e-12);
}

TEST_CASE("Newton sub-policies are injectable")
{
    DummyLaw relation{};
    AffineProblem problem{};
    AffineProblem::context_type context;
    context.rhs << 3.0, 1.0;

    fall_n::mat::Newton<32, fall_n::mat::DirectSolver, HalfStepControl> half_step_solver{};
    half_step_solver.atol = 1e-8;
    const auto half_step_result = half_step_solver.solve(problem, relation, context);

    // A custom step-control policy still converges.
    REQUIRE(half_step_result.converged);
    CHECK(std::abs(half_step_result.solution[0] - 2.0) < 1e-6);
    CHECK(std::abs(half_step_result.solution[1] - 1.0) < 1e-6);
    // The damped path needs iterations instead of one exact update.
    CHECK(half_step_result.num_iter > 0);
}

// ─── Local Newton stopped at its iteration cap ───────────────────────────────

namespace {

// Scalar return map: stress = trial − Δγ, internal variable α + Δγ, yield
// at 1. The consistency equation is the local problem's own residual.
struct ScalarReturnLaw {
    using vector_type = double;
    using trial_type = double;
    using variables_type = double;

    struct Response {
        double stress{0.0};
        double tangent{0.0};
        double variables{0.0};
        bool plastic{false};
    };
    using response_type = Response;

    [[nodiscard]] double elastic_predictor(double strain, double) const { return strain; }
    [[nodiscard]] double effective_trial(double trial, double) const { return trial; }
    [[nodiscard]] double yield_value(double trial, double) const { return trial - 1.0; }
    [[nodiscard]] response_type elastic_response(double trial, double alpha) const
    {
        return {trial, 1.0, alpha, false};
    }
    [[nodiscard]] double flow_direction(double) const { return 1.0; }
    [[nodiscard]] double evolve_variables(double alpha, double dg, double) const
    {
        return alpha + dg;
    }
    [[nodiscard]] double hardening_modulus(double) const { return 0.0; }
    [[nodiscard]] double corrected_stress(double trial, double dg, double n) const
    {
        return trial - dg * n;
    }
    [[nodiscard]] double consistent_tangent(double, double, double, double) const { return 0.0; }
};

template <typename LawType>
struct ScalarReturnContext {
    double trial{0.0};
    double effective_trial{0.0};
    double alpha{0.0};
    double flow_direction{0.0};
    double trial_overstress{0.0};
};

// r(x) = x³ − 8, root 2, Newton from x = 10.
struct CubicProblem {
    using unknown_type = double;
    using residual_type = double;
    using jacobian_type = double;

    template <typename LawType>
    using context_type = ScalarReturnContext<LawType>;

    template <typename LawType>
    [[nodiscard]] double initial_guess(const LawType&, const context_type<LawType>&) const
    {
        return 10.0;
    }
    template <typename LawType>
    [[nodiscard]] double residual(const LawType&, const context_type<LawType>&, double x) const
    {
        return x * x * x - 8.0;
    }
    template <typename LawType>
    [[nodiscard]] double jacobian(const LawType&, const context_type<LawType>&, double x) const
    {
        return 3.0 * x * x;
    }
    [[nodiscard]] double residual_norm(double r) const noexcept { return std::abs(r); }
};

// r(x) = 1e6 (x − 2) + 1e-6, root 2 − 1e-12. Doubles near 2 are 2.2e-16
// apart, so |r| cannot drop below about 9e-11: Newton stalls on round-off
// above the 1e-12 tolerance, with corrections of about 1e-16.
struct RoundoffProblem {
    using unknown_type = double;
    using residual_type = double;
    using jacobian_type = double;

    template <typename LawType>
    using context_type = ScalarReturnContext<LawType>;

    template <typename LawType>
    [[nodiscard]] double initial_guess(const LawType&, const context_type<LawType>&) const
    {
        return 10.0;
    }
    template <typename LawType>
    [[nodiscard]] double residual(const LawType&, const context_type<LawType>&, double x) const
    {
        return 1.0e6 * (x - 2.0) + 1.0e-6;
    }
    template <typename LawType>
    [[nodiscard]] double jacobian(const LawType&, const context_type<LawType>&, double) const
    {
        return 1.0e6;
    }
    [[nodiscard]] double residual_norm(double r) const noexcept { return std::abs(r); }
};

} // namespace

TEST_CASE("a local Newton stopped at its cap is reported instead of accepted")
{
    const ScalarReturnLaw relation{};
    const CubicProblem problem{};
    const CubicProblem::context_type<ScalarReturnLaw> context{};

    // Two Newton steps from 10 leave x = 4.5 with a correction of 1.4.
    const auto stopped = fall_n::mat::Newton<2>{}.solve(problem, relation, context);
    CHECK_FALSE(stopped.converged);
    CHECK_FALSE(fall_n::mat::local_solve_acceptable(stopped));

    const auto solved = fall_n::mat::Newton<40>{}.solve(problem, relation, context);
    REQUIRE(solved.converged);
    CHECK(fall_n::mat::local_solve_acceptable(solved));
    CHECK(std::abs(solved.solution - 2.0) < 1e-12);

    // The return map of a trial state reports the capped solve...
    using CappedReturn = fall_n::mat::ProblemReturn<CubicProblem, fall_n::mat::Newton<2>>;
    CHECK_THROWS_AS((void)CappedReturn{}.integrate(relation, 3.0, 0.0), fall_n::DomainError);

    // ...and the return map of an accepted state (commit) keeps the iterate.
    ScalarReturnLaw::response_type committed{};
    CHECK_NOTHROW(committed = CappedReturn{}.integrate_committed(relation, 3.0, 0.0));
    CHECK(committed.variables == doctest::Approx(stopped.solution));

    // With enough iterations the trial return goes through: Δγ = 2.
    using FullReturn = fall_n::mat::ProblemReturn<CubicProblem, fall_n::mat::Newton<40>>;
    const auto returned = FullReturn{}.integrate(relation, 3.0, 0.0);
    CHECK(returned.plastic);
    CHECK(returned.stress == doctest::Approx(1.0));
}

TEST_CASE("a local Newton that stalls on round-off is accepted")
{
    const ScalarReturnLaw relation{};
    const RoundoffProblem problem{};
    const RoundoffProblem::context_type<ScalarReturnLaw> context{};

    const auto result = fall_n::mat::Newton<20>{}.solve(problem, relation, context);

    // The residual never reaches 1e-12, but the iterate is at the precision
    // of doubles: the iteration is not reported.
    CHECK_FALSE(result.converged);
    CHECK(result.residual_norm < 1.0e-9);
    CHECK(result.correction_norm <= fall_n::mat::step_rtol * result.solution_norm);
    CHECK(fall_n::mat::local_solve_acceptable(result));

    using Return = fall_n::mat::ProblemReturn<RoundoffProblem, fall_n::mat::Newton<20>>;
    CHECK_NOTHROW((void)Return{}.integrate(relation, 3.0, 0.0));
}

// ─── Backtracking on the residual norm ───────────────────────────────────────

namespace {

// r(x) = atan(x), root 0. The full Newton step from x = 1.39174 lands at about -x, so it lowers
// the residual by less than one part in ten thousand.
struct ArcTangentProblem {
    using unknown_type = double;
    using residual_type = double;
    using jacobian_type = double;
    struct Context {};
    using context_type = Context;

    double start{1.39174};

    [[nodiscard]] double initial_guess(const DummyLaw&, const context_type&) const { return start; }
    [[nodiscard]] double residual(const DummyLaw&, const context_type&, double x) const
    {
        return std::atan(x);
    }
    [[nodiscard]] double jacobian(const DummyLaw&, const context_type&, double x) const
    {
        return 1.0 / (1.0 + x * x);
    }
    [[nodiscard]] double residual_norm(double r) const { return std::abs(r); }
};

// r(x) = x with a Jacobian of the wrong sign: the correction points away from the root, and no
// step along it lowers the residual.
struct AscentProblem {
    using unknown_type = double;
    using residual_type = double;
    using jacobian_type = double;
    struct Context {};
    using context_type = Context;

    [[nodiscard]] double initial_guess(const DummyLaw&, const context_type&) const { return 1.0; }
    [[nodiscard]] double residual(const DummyLaw&, const context_type&, double x) const
    {
        return x;
    }
    [[nodiscard]] double jacobian(const DummyLaw&, const context_type&, double) const
    {
        return -1.0;
    }
    [[nodiscard]] double residual_norm(double r) const { return std::abs(r); }
};

// r(x) = x - a in the plane, with the admissible set x >= 0. It records the smallest component
// at which the residual was evaluated.
struct HalfSpaceProblem {
    using unknown_type = Eigen::Vector2d;
    using residual_type = Eigen::Vector2d;
    using jacobian_type = Eigen::Matrix2d;
    struct Context {};
    using context_type = Context;

    Eigen::Vector2d root{-1.0, 0.5};
    double* smallest{nullptr};

    [[nodiscard]] unknown_type initial_guess(const DummyLaw&, const context_type&) const
    {
        return {1.0, 1.0};
    }
    [[nodiscard]] residual_type
    residual(const DummyLaw&, const context_type&, const unknown_type& x) const
    {
        *smallest = std::min(*smallest, x.minCoeff());
        return x - root;
    }
    [[nodiscard]] jacobian_type
    jacobian(const DummyLaw&, const context_type&, const unknown_type&) const
    {
        return jacobian_type::Identity();
    }
    [[nodiscard]] double residual_norm(const residual_type& r) const { return r.norm(); }
    [[nodiscard]] unknown_type project(const unknown_type& x) const { return x.cwiseMax(0.0); }
};

} // namespace

TEST_CASE("backtracking takes only steps with sufficient decrease")
{
    const DummyLaw relation{};
    const ArcTangentProblem problem{};
    const ArcTangentProblem::context_type context{};
    const double c1 = 1.0e-4;

    const double x = problem.start;
    const double r = problem.residual(relation, context, x);
    const double newton_step = -r / problem.jacobian(relation, context, x);

    // The full step lowers the norm, by less than the Armijo test asks.
    const double full = std::abs(problem.residual(relation, context, x + newton_step));
    REQUIRE(full < std::abs(r));
    REQUIRE(full > (1.0 - c1) * std::abs(r));

    const double step = fall_n::mat::Backtracking<>{}.compute(problem, relation, context, x,
                                                              newton_step, std::abs(r));
    const double scale = step / newton_step;
    INFO("accepted scale " << scale);
    CHECK(scale == 0.5);
    CHECK(std::abs(problem.residual(relation, context, x + step)) <=
          (1.0 - c1 * scale) * std::abs(r));

    // Undamped Newton diverges from x = 2, beyond the critical point 1.3917 of atan.
    const ArcTangentProblem far_start{2.0};
    CHECK_FALSE(fall_n::mat::Newton<40>{}.solve(far_start, relation, context).converged);
    const auto solved =
        fall_n::mat::Newton<40, fall_n::mat::DirectSolver, fall_n::mat::Backtracking<>>{}.solve(
            far_start, relation, context);
    CHECK(solved.converged);
    CHECK(std::abs(solved.solution) < 1.0e-12);
}

TEST_CASE("backtracking that finds no decrease leaves the iterate and is reported")
{
    const DummyLaw relation{};
    const AscentProblem problem{};
    const AscentProblem::context_type context{};

    const double step =
        fall_n::mat::Backtracking<>{}.compute(problem, relation, context, 1.0, 1.0, 1.0);
    CHECK(step == 0.0);

    // The correction of a singular Jacobian is infinite, and the step is still zero.
    CHECK(fall_n::mat::Backtracking<>{}.compute(problem, relation, context, 1.0,
                                                std::numeric_limits<double>::infinity(),
                                                1.0) == 0.0);

    const auto result =
        fall_n::mat::Newton<20, fall_n::mat::DirectSolver, fall_n::mat::Backtracking<>>{}.solve(
            problem, relation, context);
    INFO("solution " << result.solution << " after " << result.num_iter << " corrections");
    CHECK_FALSE(result.converged);
    CHECK(result.solution == 1.0);
    CHECK(result.residual_norm == 1.0);
    CHECK(result.num_iter == 0);
    CHECK_FALSE(fall_n::mat::local_solve_acceptable(result));
}

TEST_CASE("backtracking evaluates the projected candidates the solver would take")
{
    double smallest = std::numeric_limits<double>::infinity();
    const DummyLaw relation{};
    const HalfSpaceProblem problem{.smallest = &smallest};
    const HalfSpaceProblem::context_type context{};

    const Eigen::Vector2d x{1.0, 1.0};
    const Eigen::Vector2d r = x - problem.root;
    const Eigen::Vector2d step = fall_n::mat::Backtracking<>{}.compute(
        problem, relation, context, x, Eigen::Vector2d{-r}, r.norm());
    CHECK(smallest == 0.0);
    CHECK((step + r).norm() == 0.0);
}

TEST_CASE("a projection returns the admissible iterate and leaves its argument unchanged")
{
    const fall_n::mat::ConsistencyProblem<> consistency{};
    CHECK(consistency.project(-0.25) == 0.0);
    CHECK(consistency.project(0.25) == 0.25);

    const HalfSpaceProblem half_space{};
    const Eigen::Vector2d x{-1.0, 0.5};
    CHECK((fall_n::mat::detail::project(half_space, x) == Eigen::Vector2d{0.0, 0.5}));
    CHECK((x == Eigen::Vector2d{-1.0, 0.5}));

    // a problem without project leaves the iterate as it is
    const ArcTangentProblem arc_tangent{};
    CHECK(fall_n::mat::detail::project(arc_tangent, -0.5) == -0.5);
}

// ─── Nonlinear hardening ─────────────────────────────────────────────────────

namespace {

// Voce hardening, s_y = s_inf - (s_inf - s_0) exp(-delta ep), written for this test.
struct VoceHardening {
    using variables_type = fall_n::mat::IsotropicVariables;

    double s0{250.0e6};
    double s_inf{400.0e6};
    double delta{60.0};

    [[nodiscard]] double yield_stress(const variables_type& a) const
    {
        return s_inf - (s_inf - s0) * std::exp(-delta * a.eps_bar_p);
    }
    [[nodiscard]] double modulus(const variables_type& a) const
    {
        return delta * (s_inf - s0) * std::exp(-delta * a.eps_bar_p);
    }
    [[nodiscard]] variables_type evolve(const variables_type& a, double dg) const
    {
        return {a.eps_bar_p + std::sqrt(2.0 / 3.0) * dg};
    }
};

template <class Space, class Hardening, class Return>
using VonMisesLaw = fall_n::mat::Plasticity<Space,
                                            fall_n::mat::VonMises,
                                            Hardening,
                                            fall_n::mat::AssociatedFlow,
                                            fall_n::mat::EquivalentYield,
                                            Return>;

template <class Return>
using Voce3D = VonMisesLaw<fall_n::mat::Solid3D, VoceHardening, Return>;

[[nodiscard]] Eigen::Vector<double, 6> sheared_strain()
{
    return (Eigen::Vector<double, 6>() << 6.0e-3, -2.0e-3, -2.5e-3, 1.0e-3, 5.0e-4, 2.0e-3)
        .finished();
}

// Root of sqrt(3/2)|s_trial| - sqrt(2/3) 3G dg - s_y(sqrt(2/3) dg) = 0 from the virgin state, by
// Newton in extended precision on the increment of equivalent plastic strain.
[[nodiscard]] double voce_multiplier(double q_trial, double G, const VoceHardening& h)
{
    long double p = 0.0L;
    for (int i = 0; i < 60; ++i) {
        const long double decay = std::exp(-static_cast<long double>(h.delta) * p);
        const long double f = q_trial - 3.0L * G * p - h.s_inf + (h.s_inf - h.s0) * decay;
        p += f / (3.0L * G + h.delta * (h.s_inf - h.s0) * decay);
    }
    return static_cast<double>(p * std::sqrt(1.5L));
}

} // namespace

// The closed-form multiplier is the root of the consistency condition for linear hardening only.
// With Voce hardening it would leave the stress of sheared_strain() 1.7 % off the yield surface,
// so RadialReturn does not integrate that law.
static_assert(fall_n::mat::LinearHardening<fall_n::mat::LinearIsotropicHardening>);
static_assert(fall_n::mat::HardeningLaw<VoceHardening>);
static_assert(!fall_n::mat::LinearHardening<VoceHardening>);
static_assert(
    !fall_n::mat::ReturnMapping<fall_n::mat::RadialReturn, Voce3D<fall_n::mat::RadialReturn>>);
static_assert(
    fall_n::mat::ReturnMapping<fall_n::mat::NewtonReturn<>, Voce3D<fall_n::mat::NewtonReturn<>>>);

TEST_CASE("the Newton return puts the stress on the yield surface of nonlinear hardening")
{
    using Law = Voce3D<fall_n::mat::NewtonReturn<>>;
    const VoceHardening hardening{};
    const Law law{200.0e9, 0.3, hardening};

    Law::variables_type alpha{};
    for (const double scale : {0.4, 1.0, 1.7}) {
        const Eigen::Vector<double, 6> strain = scale * sheared_strain();
        fall_n::mat::Strain<6> eps;
        eps.set_strain(strain);

        // Consistent tangent against central differences of the stress at the same state.
        const double h = 1.0e-8;
        Eigen::Matrix<double, 6, 6> C_fd;
        for (int j = 0; j < 6; ++j) {
            fall_n::mat::Strain<6> plus;
            fall_n::mat::Strain<6> minus;
            Eigen::Vector<double, 6> x = strain;
            x(j) += h;
            plus.set_strain(x);
            x(j) -= 2.0 * h;
            minus.set_strain(x);
            const auto s_plus = fall_n::test::stress(law, plus, alpha);
            const auto s_minus = fall_n::test::stress(law, minus, alpha);
            C_fd.col(j) = (s_plus.components() - s_minus.components()) / (2.0 * h);
        }
        const Eigen::Matrix<double, 6, 6> C = fall_n::test::tangent(law, eps, alpha);
        CHECK((C - C_fd).norm() < 1.0e-6 * C_fd.norm());

        const auto sigma = fall_n::test::stress(law, eps, alpha);
        const Eigen::Vector<double, 6> s = sigma.components();
        fall_n::test::commit(law, alpha, eps);
        const double q = fall_n::mat::VonMises::equivalent_stress(law.make_trial(s));
        CHECK(q == doctest::Approx(law.yield_stress(alpha)).epsilon(1e-11));
    }
}

// ─── Convergence of the consistency equation in Pa ───────────────────────────

TEST_CASE("the consistency solve converges relative to the yield stress")
{
    using Newton = fall_n::mat::Newton<>;
    const fall_n::mat::ConsistencyProblem<> problem{};

    // Solves one step from the virgin state and returns the report and the trial state.
    const auto solve = [&problem](const auto& law, double scale) {
        using Law = std::remove_cvref_t<decltype(law)>;
        const typename Law::variables_type alpha{};
        const typename Law::vector_type strain = scale * sheared_strain();
        const auto trial = law.elastic_predictor(strain, alpha);
        const fall_n::mat::ConsistencyContext<Law> context{
            trial, trial, alpha, law.flow_direction(trial), law.yield_value(trial, alpha)};
        REQUIRE(context.trial_overstress > 0.0);
        return std::pair{Newton{}.solve(problem, law, context), trial};
    };

    const VonMisesLaw<fall_n::mat::Solid3D, fall_n::mat::LinearIsotropicHardening,
                      fall_n::mat::NewtonReturn<>>
        linear{{.E = 200.0e9, .nu = 0.3, .sigma_y = 250.0e6, .H = 10.0e9}};
    const VoceHardening hardening{};
    const Voce3D<fall_n::mat::NewtonReturn<>> voce{200.0e9, 0.3, hardening};

    for (const double scale : {0.3, 0.7, 1.0, 1.9, 4.3}) {
        // Linear hardening: the closed form is the starting point and already the root.
        const auto [linear_report, linear_trial] = solve(linear, scale);
        INFO("linear hardening: " << linear_report.num_iter << " corrections, residual "
                                  << linear_report.residual_norm << " Pa");
        CHECK(linear_report.converged);
        CHECK(linear_report.num_iter == 0);

        // Voce hardening: quadratic convergence from the linearized multiplier.
        const auto [voce_report, voce_trial] = solve(voce, scale);
        INFO("Voce hardening: " << voce_report.num_iter << " corrections, residual "
                                << voce_report.residual_norm << " Pa");
        CHECK(voce_report.converged);
        CHECK(voce_report.num_iter <= 5);

        const double exact = voce_multiplier(fall_n::mat::VonMises::equivalent_stress(voce_trial),
                                             voce.shear_modulus(), hardening);
        CHECK(voce_report.solution == doctest::Approx(exact).epsilon(1e-13));

        // The stress of both multipliers, to the round-off of the trial stress.
        const double sigma = voce.corrected_stress(voce_trial, voce_report.solution,
                                                   voce.flow_direction(voce_trial))[0];
        const double sigma_exact =
            voce.corrected_stress(voce_trial, exact, voce.flow_direction(voce_trial))[0];
        CHECK(std::abs(sigma - sigma_exact) <= 1.0e-14 * voce_trial.stress.norm());
    }
}

// ─── Finite-difference consistency Jacobian ──────────────────────────────────

namespace {

// YieldResidual that records the smallest multiplier it is asked for.
struct RecordingResidual {
    double* smallest{nullptr};

    template <typename LawType>
    [[nodiscard]] double value(const LawType& relation,
                               const typename LawType::trial_type& trial,
                               const typename LawType::variables_type& alpha,
                               double delta_gamma,
                               const typename LawType::vector_type& flow_direction) const
    {
        *smallest = std::min(*smallest, delta_gamma);
        return fall_n::mat::YieldResidual{}.value(relation, trial, alpha, delta_gamma,
                                                  flow_direction);
    }
};

} // namespace

TEST_CASE("the finite-difference Jacobian stays at admissible multipliers")
{
    const auto check = [](const auto& law, const auto& strain) {
        using Law = std::remove_cvref_t<decltype(law)>;
        const typename Law::variables_type alpha{};
        const auto trial = law.elastic_predictor(strain, alpha);
        const auto n = law.flow_direction(trial);

        for (const double dg : {0.0, 1.0e-12, 1.0e-9, 1.0e-7, 1.0e-5, 1.0e-3}) {
            double smallest = std::numeric_limits<double>::infinity();
            const RecordingResidual residual{&smallest};
            const double fd = fall_n::mat::FdJacobian<>{}.value(law, residual, trial, alpha, dg, n);
            const double exact =
                fall_n::mat::AnalyticJacobian{}.value(law, residual, trial, alpha, dg, n);
            INFO("multiplier " << dg << ": smallest evaluated " << smallest << ", slope " << fd
                               << " against " << exact);
            CHECK(smallest >= 0.0);
            CHECK(fd == doctest::Approx(exact).epsilon(1e-8));
        }
    };

    // The same material in Pa and in GPa, where the hardening saturates over a multiplier
    // of about 1e-4.
    VoceHardening fast{250.0e6, 400.0e6, 2.0e4};
    check(Voce3D<fall_n::mat::NewtonReturn<>>{200.0e9, 0.3, fast}, sheared_strain());
    VoceHardening fast_GPa{0.250, 0.400, 2.0e4};
    check(Voce3D<fall_n::mat::NewtonReturn<>>{200.0, 0.3, fast_GPa}, sheared_strain());
    check(VonMisesLaw<fall_n::mat::Uniaxial, VoceHardening, fall_n::mat::NewtonReturn<>>{200.0e9,
                                                                                         0.3, fast},
          Eigen::Vector<double, 1>{6.0e-3});
}

// ─── Elastic constants and softening a return can integrate ──────────────────

TEST_CASE("constants without a response are rejected at construction")
{
    using Law3D = fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>;
    using Law1D = fall_n::mat::J2Plasticity<fall_n::mat::Uniaxial>;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (const double nu : {0.5, 0.6, -1.0, nan}) {
        CHECK_THROWS_KIND((Law3D{{.E = 200.0, .nu = nu, .sigma_y = 0.250, .H = 10.0}}),
                          fall_n::ErrorKind::input);
    }
    for (const double E : {0.0, -200.0, nan}) {
        CHECK_THROWS_KIND((Law3D{{.E = E, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}),
                          fall_n::ErrorKind::input);
        CHECK_THROWS_KIND((Law1D{{.E = E, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}}),
                          fall_n::ErrorKind::input);
    }

    // Softening as steep as the elastic unloading: H = -3G in three dimensions and H = -E in
    // uniaxial stress leave the consistency equation without a root.
    const double E = 200.0;
    const double three_mu = 3.0 * E / (2.0 * 1.3);
    CHECK_THROWS_KIND((Law3D{{.E = E, .nu = 0.3, .sigma_y = 0.250, .H = -three_mu}}),
                      fall_n::ErrorKind::input);
    CHECK_THROWS_KIND((Law1D{{.E = E, .nu = 0.3, .sigma_y = 0.250, .H = -E}}),
                      fall_n::ErrorKind::input);

    // Milder softening and perfect plasticity are integrated.
    CHECK_NOTHROW((Law3D{{.E = E, .nu = 0.3, .sigma_y = 0.250, .H = -0.9 * three_mu}}));
    CHECK_NOTHROW((Law1D{{.E = E, .nu = 0.3, .sigma_y = 0.250, .H = -0.9 * E}}));
    CHECK_NOTHROW((Law3D{{.E = E, .nu = 0.499, .sigma_y = 0.250, .H = 0.0}}));
}

// ─── Compositions the closed forms cover ─────────────────────────────────────

namespace {

// Hydrostatic-pressure criterion, q = |p| with the normal along the identity.
struct PressureCriterion {
    template <std::size_t N>
    [[nodiscard]] double equivalent_stress(const fall_n::mat::ElasticTrial<N>& trial) const
    {
        return std::abs(trial.hydrostatic);
    }
    template <std::size_t N>
    [[nodiscard]] Eigen::Vector<double, N> gradient(const fall_n::mat::ElasticTrial<N>&) const
    {
        Eigen::Vector<double, N> n = Eigen::Vector<double, N>::Zero();
        n.template head<3>().setConstant(1.0 / std::sqrt(3.0));
        return n;
    }
};

// Flow along the first axis, whatever the criterion.
struct AxialFlow {
    template <std::size_t N, typename YieldF>
    [[nodiscard]] Eigen::Vector<double, N> direction(const YieldF&,
                                                     const fall_n::mat::ElasticTrial<N>&) const
    {
        return Eigen::Vector<double, N>::Unit(0);
    }
};

// Yield function in squared form, f = q^2 - s_y^2, whose slopes depend on the stress.
struct SquaredYield {
    template <std::size_t N, typename Criterion, typename Hardening>
    [[nodiscard]] double value(const Criterion& yield,
                               const fall_n::mat::ElasticTrial<N>& trial,
                               const Hardening& hardening,
                               const typename Hardening::variables_type& state) const
    {
        const double q = yield.equivalent_stress(trial);
        const double s_y = hardening.yield_stress(state);
        return q * q - s_y * s_y;
    }
};

using fall_n::mat::AssociatedFlow;
using fall_n::mat::EquivalentYield;
using fall_n::mat::LinearIsotropicHardening;
using fall_n::mat::VonMises;

template <class Criterion, class Flow, class YieldFn>
concept Composes = requires {
    typename fall_n::mat::Plasticity<fall_n::mat::Solid3D, Criterion, LinearIsotropicHardening,
                                     Flow, YieldFn>;
};

// Each part models the concept of its slot...
static_assert(fall_n::mat::YieldCriterion<PressureCriterion, 6>);
static_assert(fall_n::mat::FlowRule<AxialFlow, 6, VonMises>);
static_assert(fall_n::mat::YieldFunction<SquaredYield, 6, VonMises, LinearIsotropicHardening>);

// ...and the return map and the tangent of the law hold for none of them.
static_assert(Composes<VonMises, AssociatedFlow, EquivalentYield>);
static_assert(Composes<VonMises, AssociatedFlow, OffsetYieldFunction<50>>);
static_assert(!Composes<PressureCriterion, AssociatedFlow, EquivalentYield>);
static_assert(!Composes<VonMises, AxialFlow, EquivalentYield>);
static_assert(!Composes<VonMises, AssociatedFlow, SquaredYield>);

// Linear hardening about a yield surface whose center is not the origin.
struct ShiftedHardening {
    struct State {
        double eps_bar_p{0.0};
        Eigen::Vector<double, 6> backstress =
            (Eigen::Vector<double, 6>() << 40.0, -30.0, -10.0, 5.0, 0.0, 20.0).finished();
    };
    using variables_type = State;
    static constexpr bool has_constant_modulus = true;

    double s0{250.0};
    double H{2000.0};

    [[nodiscard]] double yield_stress(const variables_type& a) const
    {
        return s0 + H * a.eps_bar_p;
    }
    [[nodiscard]] double modulus(const variables_type&) const { return H; }
    [[nodiscard]] variables_type evolve(const variables_type& a, double dg) const
    {
        return {a.eps_bar_p + std::sqrt(2.0 / 3.0) * dg, a.backstress};
    }
};

} // namespace

TEST_CASE("a yield surface with a fixed center keeps the closed forms exact")
{
    using Law = VonMisesLaw<fall_n::mat::Solid3D, ShiftedHardening, fall_n::mat::RadialReturn>;
    const Law law{200.0e3, 0.3, ShiftedHardening{}};
    const Law::variables_type virgin{};

    const auto stress_at = [&law, &virgin](const Eigen::Vector<double, 6>& strain) {
        fall_n::mat::Strain<6> eps;
        eps.set_strain(strain);
        const auto sigma = fall_n::test::stress(law, eps, virgin);
        return Eigen::Vector<double, 6>{sigma.components()};
    };

    const Eigen::Vector<double, 6> strain = sheared_strain();
    fall_n::mat::Strain<6> eps;
    eps.set_strain(strain);
    auto alpha = virgin;
    fall_n::test::commit(law, alpha, eps);

    // |s - beta| reaches the hardened yield stress.
    const auto corrected = law.effective_trial(law.make_trial(stress_at(strain)), alpha);
    CHECK(VonMises::equivalent_stress(corrected) ==
          doctest::Approx(law.yield_stress(alpha)).epsilon(1e-12));

    const double h = 1.0e-8;
    Eigen::Matrix<double, 6, 6> C_fd;
    for (int j = 0; j < 6; ++j) {
        const Eigen::Vector<double, 6> step = h * Eigen::Vector<double, 6>::Unit(j);
        C_fd.col(j) = (stress_at(strain + step) - stress_at(strain - step)) / (2.0 * h);
    }
    const Eigen::Matrix<double, 6, 6> C = fall_n::test::tangent(law, eps, virgin);
    CHECK((C - C_fd).norm() < 1.0e-6 * C_fd.norm());
}
