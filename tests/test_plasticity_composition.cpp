// Tests the decomposed plasticity architecture PlasticityRelation<Policy, YieldF, Hardening,
// Flow>: the building blocks, return mapping and consistent tangent, the J2 aliases, the
// compile-time customization points, type erasure, the external algorithmic-state path and
// the generic local nonlinear solver. Pure material-level tests.

#include <utility>
#include <cmath>

#include "doctest.h"

// Building blocks (directly)
#include "../src/materials/constitutive_models/non_lineal/plasticity/PlasticityConcepts.hh"
#include "../src/materials/constitutive_models/non_lineal/plasticity/VonMises.hh"
#include "../src/materials/constitutive_models/non_lineal/plasticity/IsotropicHardening.hh"
#include "../src/materials/constitutive_models/non_lineal/plasticity/AssociatedFlow.hh"

// Composed relation
#include "../src/materials/constitutive_models/non_lineal/PlasticityRelation.hh"

// J2 aliases (J2PlasticityRelation, J2InternalVariables)
#include "../src/materials/constitutive_models/non_lineal/InelasticRelation.hh"

// MaterialInstance + named aliases
#include "../src/materials/LinealElasticMaterial.hh"

// Type-erasure + strategies
#include "../src/materials/Material.hh"
#include "../src/materials/update_strategy/IntegrationStrategy.hh"
#include "../src/materials/local_problem/LocalLinearSolver.hh"
#include "../src/materials/local_problem/LocalStepControl.hh"
#include "../src/materials/local_problem/LocalNonlinearProblem.hh"
#include "../src/materials/local_problem/NewtonLocalSolver.hh"
#include "../src/materials/constitutive_models/non_lineal/plasticity/ScalarConsistencyProblem.hh"
#include <fall_n/util/DomainError.hh>


// ─── Helpers ─────────────────────────────────────────────────────────────────

template <typename D1, typename D2>
bool approx_equal(const Eigen::MatrixBase<D1>& a,
                  const Eigen::MatrixBase<D2>& b,
                  double tol = 1e-10) {
    return (a - b).norm() < tol;
}

template <int OffsetMilliUnits>
struct OffsetYieldFunction {
    template <std::size_t N, typename YieldCriterionT, typename HardeningT>
    [[nodiscard]] double value(const YieldCriterionT& yield,
                               const fall_n::mat::TrialState<N>& trial,
                               const HardeningT& hardening,
                               const typename HardeningT::StateT& state) const {
        return fall_n::mat::StandardYieldFunction{}.value(yield, trial, hardening, state)
             - static_cast<double>(OffsetMilliUnits) * 1.0e-3;
    }
};

struct HalfStepReturnAlgorithm {
    template <typename Relation>
    [[nodiscard]] auto integrate(
        const Relation& relation,
        const typename Relation::StrainVectorT& total_strain,
        const typename Relation::InternalVariablesT& alpha) const
        -> typename Relation::ReturnMapResultT
    {
        auto trial = relation.elastic_predictor(total_strain, alpha);
        auto eff = relation.effective_trial(trial, alpha);
        const double f_trial = relation.evaluate_yield_function(eff, alpha);

        if (f_trial <= 0.0) {
            return relation.make_elastic_result(trial, alpha);
        }

        const double H_mod = relation.hardening_modulus(alpha);
        const double delta_gamma =
            0.5 * relation.consistency_increment(f_trial, H_mod);
        const auto n_hat = relation.flow_direction(eff);

        typename Relation::ReturnMapResultT out{};
        out.stress = relation.corrected_stress(trial, delta_gamma, n_hat);
        out.tangent = relation.consistent_tangent(eff, delta_gamma, H_mod, n_hat);
        out.alpha_new = relation.evolve_internal_variables(alpha, delta_gamma, n_hat);
        out.plastic = true;
        return out;
    }
};

template <int OffsetMilliUnits>
struct OffsetConsistencyResidual {
    template <typename Relation>
    [[nodiscard]] double value(
        const Relation& relation,
        const typename Relation::TrialStateT& trial,
        const typename Relation::InternalVariablesT& alpha,
        double delta_gamma,
        const typename Relation::StrainVectorT& flow_direction) const
    {
        return fall_n::mat::StandardConsistencyResidual{}.value(
                   relation, trial, alpha, delta_gamma, flow_direction)
             - static_cast<double>(OffsetMilliUnits) * 1.0e-3;
    }
};

struct DummyLocalRelation {};

struct HalfStepControl {
    template <typename Problem, typename Relation, typename ContextT>
    [[nodiscard]] auto compute(
        const Problem&,
        const Relation&,
        const ContextT&,
        const typename Problem::UnknownT&,
        const typename Problem::UnknownT& delta_unknown,
        double) const
        -> typename Problem::UnknownT
    {
        return 0.5 * delta_unknown;
    }
};

struct AffineTwoEquationProblem {
    using UnknownT = Eigen::Vector2d;
    using ResidualT = Eigen::Vector2d;
    using JacobianT = Eigen::Matrix2d;

    struct ContextT {
        Eigen::Vector2d rhs{Eigen::Vector2d::Zero()};
    };

    [[nodiscard]] UnknownT initial_guess(
        const DummyLocalRelation&,
        const ContextT&) const
    {
        return UnknownT::Zero();
    }

    [[nodiscard]] ResidualT residual(
        const DummyLocalRelation&,
        const ContextT& context,
        const UnknownT& x) const
    {
        ResidualT r;
        r[0] = x[0] + x[1] - context.rhs[0];
        r[1] = x[0] - x[1] - context.rhs[1];
        return r;
    }

    [[nodiscard]] JacobianT jacobian(
        const DummyLocalRelation&,
        const ContextT&,
        const UnknownT&) const
    {
        JacobianT J;
        J << 1.0, 1.0,
             1.0, -1.0;
        return J;
    }

    [[nodiscard]] double residual_norm(const ResidualT& r) const
    {
        return r.norm();
    }
};


// ─── VonMises yield criterion ────────────────────────────────────────────────

TEST_CASE("von Mises yield criterion") {
    fall_n::mat::VonMises vm;

    // Build a TrialState manually: uniaxial stress σ = [σ_11, 0, 0, 0, 0, 0]
    fall_n::mat::TrialState<6> trial;
    double sigma_11 = 300.0;
    trial.stress     = (Eigen::Vector<double, 6>() << sigma_11, 0, 0, 0, 0, 0).finished();
    trial.deviatoric = trial.stress;
    double p = sigma_11 / 3.0;
    trial.deviatoric[0] -= p;
    trial.deviatoric[1] -= p;
    trial.deviatoric[2] -= p;
    trial.hydrostatic = p;

    // Voigt norm: ||s||² = s₁² + s₂² + s₃² (no shear)
    double s_norm = std::sqrt(trial.deviatoric[0]*trial.deviatoric[0]
                            + trial.deviatoric[1]*trial.deviatoric[1]
                            + trial.deviatoric[2]*trial.deviatoric[2]);
    trial.deviatoric_norm = s_norm;

    // Equivalent stress: σ_eq = √(3/2) ||s|| = |σ_11| for uniaxial
    double q = vm.equivalent_stress(trial);
    CHECK(std::abs(q - sigma_11) < 1e-10);

    // Gradient: n̂ = s / ||s|| is a unit vector
    auto n = vm.gradient(trial);
    double n_norm = n.norm();
    CHECK(std::abs(n_norm - 1.0) < 1e-10);

    // Zero stress → zero gradient (no crash)
    fall_n::mat::TrialState<6> trial_zero{};
    auto n_zero = vm.gradient(trial_zero);
    CHECK(n_zero.norm() < 1e-30);
}


// ─── LinearIsotropicHardening ────────────────────────────────────────────────

TEST_CASE("linear isotropic hardening") {
    double sigma_y0 = 250.0;
    double H        = 10.0;
    fall_n::mat::LinearIsotropicHardening hard{sigma_y0, H};

    // Initial state (zero plastic strain): yield stress σ_y0 and modulus H
    IsotropicHardeningState state{};
    CHECK(std::abs(hard.yield_stress(state) - sigma_y0) < 1e-15);
    CHECK(std::abs(hard.modulus(state) - H) < 1e-15);

    // Evolve with Δγ = 0.1
    double delta_gamma = 0.1;
    auto state2 = hard.evolve(state, delta_gamma);
    double expected_eps_bar_p = std::sqrt(2.0 / 3.0) * delta_gamma;
    double expected_sigma_y   = sigma_y0 + H * expected_eps_bar_p;

    CHECK(std::abs(state2.equivalent_plastic_strain - expected_eps_bar_p) < 1e-15);
    CHECK(std::abs(hard.yield_stress(state2) - expected_sigma_y) < 1e-12);

    // evolve does not mutate the source state (functional style)
    CHECK(std::abs(state.equivalent_plastic_strain) < 1e-30);
}


// ─── AssociatedFlow delegates to yield gradient ──────────────────────────────

TEST_CASE("associated flow direction equals the yield gradient") {
    fall_n::mat::VonMises vm;
    fall_n::mat::AssociatedFlow flow;

    // Some arbitrary trial state
    fall_n::mat::TrialState<6> trial;
    trial.stress     = (Eigen::Vector<double, 6>() << 200, -50, -50, 30, 0, 10).finished();
    trial.deviatoric = trial.stress;
    double p = (trial.stress[0] + trial.stress[1] + trial.stress[2]) / 3.0;
    trial.deviatoric[0] -= p; trial.deviatoric[1] -= p; trial.deviatoric[2] -= p;
    trial.deviatoric_norm = std::sqrt(
        trial.deviatoric[0]*trial.deviatoric[0]
      + trial.deviatoric[1]*trial.deviatoric[1]
      + trial.deviatoric[2]*trial.deviatoric[2]
      + 2.0*(trial.deviatoric[3]*trial.deviatoric[3]
           + trial.deviatoric[4]*trial.deviatoric[4]
           + trial.deviatoric[5]*trial.deviatoric[5]));
    trial.hydrostatic = p;

    auto n_yield = vm.gradient(trial);
    auto n_flow  = flow.direction(vm, trial);

    CHECK(approx_equal(n_yield, n_flow));
}


// ─── PlasticityRelation — full return mapping ────────────────────────────────

TEST_CASE("plasticity relation return mapping and consistent tangent") {
    using PlRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;

    PlRel rel{200.0, 0.3, 0.250, 10.0};

    // Elastic regime: the tangent equals the elastic tangent below yield.
    fall_n::mat::Strain<6> eps_small;
    eps_small.set_strain(
        (Eigen::Vector<double, 6>() << 1e-6, -3e-7, -3e-7, 0, 0, 0).finished());

    (void)rel.compute_response(eps_small);  // populate cache
    auto C_e = rel.elastic_tangent();
    auto C_t = rel.tangent(eps_small);
    CHECK(approx_equal(C_t, C_e, 1e-6));

    // Plastic regime: the consistent tangent differs from the elastic one.
    fall_n::mat::Strain<6> eps_large;
    eps_large.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    (void)rel.compute_response(eps_large);  // populate cache
    auto C_ep = rel.tangent(eps_large);
    double diff = (C_ep - C_e).norm();
    CHECK(diff > 1e-6);

    // update (commit) evolves the internal variables: ε̄^p starts at zero and grows.
    CHECK(rel.internal_state().eps_bar_p() < 1e-30);

    rel.update(eps_large);
    double eps_bar_p = rel.internal_state().eps_bar_p();
    CHECK(eps_bar_p > 1e-6);

    // The yield stress increases with hardening.
    double sy_now = rel.current_yield_stress();
    double sy_init = rel.initial_yield_stress();
    CHECK(sy_now > sy_init);

    // Component accessors
    [[maybe_unused]] const auto& yf = rel.yield_criterion();
    [[maybe_unused]] const auto& hl = rel.hardening_law();
    [[maybe_unused]] const auto& fr = rel.flow_rule();
    CHECK(rel.young_modulus()  == 200.0);
    CHECK(rel.poisson_ratio()  == 0.3);
}


// ─── J2PlasticityRelation alias ──────────────────────────────────────────────

TEST_CASE("J2 aliases match the composed plasticity relation") {
    // Alias construction: J2PlasticityRelation<3D>{E, ν, σ_y0, H}
    J2PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial> alias_relation{200.0, 0.3, 0.250, 10.0};

    // Explicit composition
    fall_n::mat::PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises,
                       fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>
        composed{200.0, 0.3, 0.250, 10.0};

    // Both must produce identical stress and tangent
    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_alias = alias_relation.compute_response(eps);
    auto sigma_composed = composed.compute_response(eps);

    CHECK(approx_equal(sigma_alias.components(), sigma_composed.components()));

    auto C_alias = alias_relation.tangent(eps);
    auto C_composed = composed.tangent(eps);
    CHECK(approx_equal(C_alias, C_composed));

    // Named material alias through MaterialInstance
    fall_n::mat::J2PlasticMaterial3D mat{200.0, 0.3, 0.250, 10.0};
    auto sigma_via_instance = mat.compute_response(eps);
    CHECK(approx_equal(sigma_via_instance.components(), sigma_composed.components()));

    // J2InternalVariables alias accessors
    J2InternalVariables<6> iv;
    iv.plastic_strain = Eigen::Vector<double, 6>::Ones() * 0.001;
    iv.hardening_state.equivalent_plastic_strain = 0.05;
    CHECK(std::abs(iv.eps_bar_p() - 0.05) < 1e-15);
    CHECK(std::abs(iv.eps_p()[0] - 0.001) < 1e-15);
}


// ─── Orthogonal composition — different hardening parameters ─────────────────

TEST_CASE("same yield criterion with different hardening gives different responses") {
    using Rel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;

    // Same elastic + yield, different hardening
    Rel soft{200.0, 0.3, fall_n::mat::LinearIsotropicHardening{0.250, 0.0}};   // perfect plasticity
    Rel hard{200.0, 0.3, fall_n::mat::LinearIsotropicHardening{0.250, 100.0}}; // strong hardening

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_soft = soft.compute_response(eps);
    auto sigma_hard = hard.compute_response(eps);

    double diff = (sigma_hard.components() - sigma_soft.components()).norm();
    CHECK(diff > 1e-6);

    // With strong hardening, stress must be larger (more resistance)
    // Compare von Mises equivalent
    double q_soft = sigma_soft.components().head<3>().sum() / 3.0;
    double q_hard = sigma_hard.components().head<3>().sum() / 3.0;
    // Since uniaxial-like loading, σ₁₁ should be larger for harder material
    CHECK(sigma_hard[0] > sigma_soft[0]);
    (void)q_soft; (void)q_hard;

    // Consistent tangent must also differ
    auto C_soft = soft.tangent(eps);
    auto C_hard = hard.tangent(eps);
    double tangent_diff = (C_hard - C_soft).norm();
    CHECK(tangent_diff > 1e-6);
}


// ─── YieldFunction customization point ──────────────────────────────────────

TEST_CASE("a custom yield function changes the response") {
    using StandardRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    using ShiftedRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        OffsetYieldFunction<50>>;

    static_assert(fall_n::mat::YieldFunctionPolicy<fall_n::mat::StandardYieldFunction, 6, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening>);
    static_assert(fall_n::mat::YieldFunctionPolicy<OffsetYieldFunction<50>, 6, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening>);

    StandardRel standard{200.0, 0.3, 0.250, 10.0};
    ShiftedRel shifted{200.0, 0.3, 0.250, 10.0};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.0013, -0.00039, -0.00039, 0, 0, 0).finished());

    auto sigma_standard = standard.compute_response(eps);
    auto sigma_shifted = shifted.compute_response(eps);
    auto C_standard = standard.tangent(eps);
    auto C_shifted = shifted.tangent(eps);

    const double stress_diff =
        (sigma_standard.components() - sigma_shifted.components()).norm();
    const double tangent_diff = (C_standard - C_shifted).norm();

    // The shifted yield function changes the overstress and the yielding.
    CHECK(stress_diff > 1e-6);
    CHECK(tangent_diff > 1e-6);

    [[maybe_unused]] const auto& yf = shifted.yield_function();
}


// ─── ReturnAlgorithm customization point ────────────────────────────────────

TEST_CASE("a custom return algorithm changes the response") {
    using StandardRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    using HalfStepRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        HalfStepReturnAlgorithm>;

    static_assert(fall_n::mat::ReturnAlgorithmPolicy<fall_n::mat::StandardRadialReturnAlgorithm, StandardRel>);
    static_assert(fall_n::mat::ReturnAlgorithmPolicy<HalfStepReturnAlgorithm, HalfStepRel>);

    StandardRel standard{200.0, 0.3, 0.250, 10.0};
    HalfStepRel half_step{200.0, 0.3, 0.250, 10.0};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_standard = standard.compute_response(eps);
    auto sigma_half_step = half_step.compute_response(eps);
    auto C_standard = standard.tangent(eps);
    auto C_half_step = half_step.tangent(eps);

    const double stress_diff =
        (sigma_standard.components() - sigma_half_step.components()).norm();
    const double tangent_diff = (C_standard - C_half_step).norm();

    // The half-step correction changes the stress and the algorithmic tangent.
    CHECK(stress_diff > 1e-6);
    CHECK(tangent_diff > 1e-6);

    [[maybe_unused]] const auto& ra = half_step.return_algorithm();
}


// ─── Type-erasure integration ────────────────────────────────────────────────

TEST_CASE("plasticity relation through Material type erasure") {
    // Explicit PlasticityRelation spelling
    using PlRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening>;

    using MatInst = fall_n::mat::MaterialInstance<PlRel, fall_n::mat::MemoryState>;

    MatInst instance{200.0, 0.3, 0.250, 10.0};

    // Wrap in type-erasure
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{instance, fall_n::mat::InelasticUpdate{}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma = mat.compute_response(eps);

    // Compare with the J2PlasticMaterial3D alias
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat_j2{
        fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0}, fall_n::mat::InelasticUpdate{}};
    auto sigma_j2 = mat_j2.compute_response(eps);

    CHECK(approx_equal(sigma.components(), sigma_j2.components()));

    // Commit and verify self-consistency: re-evaluating at the same
    // purely-normal strain must return the same corrected stress
    // (return-mapping idempotent when Ce·n̂ = 2G·n̂ for normal strains).
    mat.commit(eps);
    auto sigma_after = mat.compute_response(eps);
    double diff = (sigma_after.components() - sigma.components()).norm();
    CHECK(diff < 1e-10);

    // Verify that internal state actually evolved: compare committed
    // material vs a fresh one at a NON-PROPORTIONAL strain (for proportional
    // loading + linear hardening the return-mapping is path-independent).
    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain(
        (Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0, 0, 0).finished());
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat_fresh{MatInst{200.0, 0.3, 0.250, 10.0}, fall_n::mat::InelasticUpdate{}};
    auto sigma_committed = mat.compute_response(eps_np);
    auto sigma_fresh_val = mat_fresh.compute_response(eps_np);
    double state_diff = (sigma_committed.components()
                       - sigma_fresh_val.components()).norm();
    CHECK(state_diff > 1e-10);

    // Deep clone:  MaterialInstance uses shared_ptr<Relation> (flyweight).
    // For inelastic materials, the relation carries mutable α, so clones
    // share internal state by design.  True independence requires separate
    // MaterialInstance construction (each with its own Relation copy).
    //
    // Here we verify that TWO independently-constructed instances wrapped
    // in type-erasure evolve independently after divergent commits.

    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat_a{
        MatInst{200.0, 0.3, 0.250, 10.0}, fall_n::mat::InelasticUpdate{}};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat_b{
        MatInst{200.0, 0.3, 0.250, 10.0}, fall_n::mat::InelasticUpdate{}};

    // Before any commit, they must agree
    auto sigma_a0 = mat_a.compute_response(eps);
    auto sigma_b0 = mat_b.compute_response(eps);
    CHECK(approx_equal(sigma_a0.components(), sigma_b0.components()));

    // Commit a at eps, b at a larger strain
    mat_a.commit(eps);
    fall_n::mat::Strain<6> eps2;
    eps2.set_strain(
        (Eigen::Vector<double, 6>() << 0.02, -0.006, -0.006, 0, 0, 0).finished());
    mat_b.commit(eps2);

    // After divergent commits they differ at any common probe
    auto sigma_a1 = mat_a.compute_response(eps);
    auto sigma_b1 = mat_b.compute_response(eps);
    double clone_diff = (sigma_b1.components() - sigma_a1.components()).norm();
    CHECK(clone_diff > 1e-10);
}


// ─── External algorithmic-state path ────────────────────────────────────────

TEST_CASE("external algorithmic state path") {
    using PlRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;

    static_assert(fall_n::mat::ExternallyStateDrivenConstitutiveRelation<PlRel>);

    PlRel rel{200.0, 0.3, 0.250, 10.0};
    typename PlRel::InternalVariablesT alpha{};

    fall_n::mat::Strain<6> eps_large;
    eps_large.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    // Commit through the external-state path only.
    rel.commit(alpha, eps_large);

    // The external state evolves; the relation-owned state stays untouched.
    CHECK(alpha.eps_bar_p() > 1e-6);
    CHECK(rel.internal_state().eps_bar_p() < 1e-30);

    // A typed constitutive site stores the algorithmic state at the site
    // level, not inside the relation.
    using MatInst = fall_n::mat::MaterialInstance<PlRel, fall_n::mat::CommittedState>;
    MatInst site{200.0, 0.3, 0.250, 10.0};
    site.update(eps_large);

    CHECK(site.internal_state().eps_bar_p() > 1e-6);
    CHECK(site.constitutive_relation().internal_state().eps_bar_p() < 1e-30);

    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain(
        (Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0, 0, 0).finished());

    auto sigma_site = site.compute_response(eps_np);
    MatInst fresh_site{200.0, 0.3, 0.250, 10.0};
    auto sigma_fresh = fresh_site.compute_response(eps_np);

    // The site-level state affects the subsequent response.
    double diff = (sigma_site.components() - sigma_fresh.components()).norm();
    CHECK(diff > 1e-10);
}


// ─── Concept verification at compile time ────────────────────────────────────

TEST_CASE("plasticity building blocks satisfy their concepts") {
    // These are compile-time checks — if we get here, they passed.
    static_assert(fall_n::mat::YieldCriterion<fall_n::mat::VonMises, 6>);
    static_assert(fall_n::mat::YieldCriterion<fall_n::mat::VonMises, 3>);
    static_assert(fall_n::mat::YieldCriterion<fall_n::mat::VonMises, 1>);
    static_assert(fall_n::mat::YieldFunctionPolicy<fall_n::mat::StandardYieldFunction, 6, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening>);

    static_assert(fall_n::mat::HardeningLaw<fall_n::mat::LinearIsotropicHardening>);

    static_assert(fall_n::mat::FlowRule<fall_n::mat::AssociatedFlow, 6, fall_n::mat::VonMises>);
    static_assert(fall_n::mat::FlowRule<fall_n::mat::AssociatedFlow, 3, fall_n::mat::VonMises>);
    static_assert(fall_n::mat::FlowRule<fall_n::mat::AssociatedFlow, 1, fall_n::mat::VonMises>);

    using J2_3D = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    static_assert(fall_n::mat::ConstitutiveRelation<J2_3D>);
    static_assert(fall_n::mat::InelasticConstitutiveRelation<J2_3D>);
    static_assert(fall_n::mat::ReturnAlgorithmPolicy<fall_n::mat::StandardRadialReturnAlgorithm, J2_3D>);
    static_assert(fall_n::mat::ConsistencyResidualPolicy<fall_n::mat::StandardConsistencyResidual, J2_3D>);
    static_assert(fall_n::mat::ConsistencyJacobianPolicy<
        fall_n::mat::StandardConsistencyJacobian, fall_n::mat::StandardConsistencyResidual, J2_3D>);
    static_assert(fall_n::mat::ConsistencyJacobianPolicy<
        fall_n::mat::FiniteDifferenceConsistencyJacobian<>, fall_n::mat::StandardConsistencyResidual, J2_3D>);
    static_assert(fall_n::mat::LocalNonlinearProblem<
        fall_n::mat::ScalarConsistencyProblem<>,
        J2_3D,
        fall_n::mat::ScalarConsistencyProblem<>::ContextT<J2_3D>>);
    static_assert(fall_n::mat::LocalNonlinearProblem<
        AffineTwoEquationProblem,
        DummyLocalRelation,
        AffineTwoEquationProblem::ContextT>);
    static_assert(fall_n::mat::LocalNonlinearSolverPolicy<
        fall_n::mat::NewtonLocalSolver<>,
        AffineTwoEquationProblem,
        DummyLocalRelation,
        AffineTwoEquationProblem::ContextT>);
    static_assert(fall_n::mat::LocalLinearSolvePolicy<
        fall_n::mat::DefaultLocalLinearSolver,
        Eigen::Vector2d,
        Eigen::Matrix2d,
        Eigen::Vector2d>);
    static_assert(fall_n::mat::LocalStepControlPolicy<
        fall_n::mat::FullStepControl,
        AffineTwoEquationProblem,
        DummyLocalRelation,
        AffineTwoEquationProblem::ContextT>);
    static_assert(fall_n::mat::LocalStepControlPolicy<
        fall_n::mat::BacktrackingResidualStepControl<>,
        AffineTwoEquationProblem,
        DummyLocalRelation,
        AffineTwoEquationProblem::ContextT>);
    static_assert(fall_n::mat::LocalStepControlPolicy<
        HalfStepControl,
        AffineTwoEquationProblem,
        DummyLocalRelation,
        AffineTwoEquationProblem::ContextT>);

    using J2_1D = fall_n::mat::PlasticityRelation<
        fall_n::mat::UniaxialMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    static_assert(fall_n::mat::ConstitutiveRelation<J2_1D>);
    static_assert(fall_n::mat::InelasticConstitutiveRelation<J2_1D>);
}

TEST_CASE("Newton consistency algorithms match the standard radial return") {
    using StandardRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;
    using NewtonRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        fall_n::mat::NewtonConsistencyReturnAlgorithm<>>;
    using NewtonFDRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        fall_n::mat::NewtonConsistencyReturnAlgorithm<
            fall_n::mat::StandardConsistencyResidual,
            fall_n::mat::FiniteDifferenceConsistencyJacobian<>>>;
    using GenericLocalRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        fall_n::mat::LocalNonlinearReturnAlgorithm<>>;

    static_assert(fall_n::mat::ReturnAlgorithmPolicy<fall_n::mat::NewtonConsistencyReturnAlgorithm<>, NewtonRel>);
    static_assert(fall_n::mat::ReturnAlgorithmPolicy<
        fall_n::mat::NewtonConsistencyReturnAlgorithm<
            fall_n::mat::StandardConsistencyResidual,
            fall_n::mat::FiniteDifferenceConsistencyJacobian<>>,
        NewtonFDRel>);
    static_assert(fall_n::mat::ReturnAlgorithmPolicy<fall_n::mat::LocalNonlinearReturnAlgorithm<>, GenericLocalRel>);

    StandardRel standard{200.0, 0.3, 0.250, 10.0};
    NewtonRel newton{200.0, 0.3, 0.250, 10.0};
    NewtonFDRel newton_fd{200.0, 0.3, 0.250, 10.0};
    GenericLocalRel generic_local{200.0, 0.3, 0.250, 10.0};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_standard = standard.compute_response(eps);
    auto sigma_newton = newton.compute_response(eps);
    auto sigma_newton_fd = newton_fd.compute_response(eps);
    auto sigma_generic_local = generic_local.compute_response(eps);

    auto C_standard = standard.tangent(eps);
    auto C_newton = newton.tangent(eps);
    auto C_newton_fd = newton_fd.tangent(eps);
    auto C_generic_local = generic_local.tangent(eps);

    const double stress_err =
        (sigma_standard.components() - sigma_newton.components()).norm();
    const double stress_fd_err =
        (sigma_standard.components() - sigma_newton_fd.components()).norm();
    const double stress_generic_err =
        (sigma_standard.components() - sigma_generic_local.components()).norm();
    const double tangent_err = (C_standard - C_newton).norm();
    const double tangent_fd_err = (C_standard - C_newton_fd).norm();
    const double tangent_generic_err = (C_standard - C_generic_local).norm();

    // Stress: Newton, finite-difference Jacobian and the generic local problem.
    CHECK(stress_err < 1e-9);
    CHECK(stress_fd_err < 1e-8);
    CHECK(stress_generic_err < 1e-9);
    // Algorithmic tangent, same order.
    CHECK(tangent_err < 1e-8);
    CHECK(tangent_fd_err < 1e-6);
    CHECK(tangent_generic_err < 1e-8);
}

TEST_CASE("uniaxial J2 is a uniaxial-stress law") {
    using RadialRel = J2PlasticityRelation<fall_n::mat::UniaxialMaterial>;
    using NewtonRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::UniaxialMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        fall_n::mat::NewtonConsistencyReturnAlgorithm<>>;

    constexpr double E = 200000.0;
    constexpr double sigma_y = 250.0;
    constexpr double H = 20000.0;
    constexpr double eps_y = sigma_y / E;
    constexpr double E_t = E * H / (E + H);

    // Poisson's ratio does not enter, since the lateral strains are free.
    const RadialRel radial{E, 0.3, sigma_y, H};
    const NewtonRel newton{E, 0.3, sigma_y, H};
    CHECK(radial.elastic_tangent()(0, 0) == E);

    for (const double sign : {1.0, -1.0}) {
        fall_n::mat::Strain<1> eps;
        eps.set_components(sign * 3.0 * eps_y);

        RadialRel::InternalVariablesT alpha{};
        const NewtonRel::InternalVariablesT virgin{};
        const double sigma = radial.compute_response(eps, alpha).components();
        const double sigma_newton =
            newton.compute_response(eps, virgin).components();

        // Bilinear response from the virgin state, the same for both returns.
        const double expected = sign * (sigma_y + E_t * 2.0 * eps_y);
        CHECK(sigma == doctest::Approx(expected).epsilon(1e-12));
        CHECK(sigma_newton == doctest::Approx(expected).epsilon(1e-12));

        // The returned stress lies on the updated yield surface, and the
        // axial plastic strain equals the equivalent plastic strain.
        radial.commit(alpha, eps);
        CHECK(std::abs(sigma) ==
              doctest::Approx(radial.current_yield_stress(alpha)).epsilon(1e-12));
        CHECK(sign * alpha.plastic_strain[0] ==
              doctest::Approx(alpha.eps_bar_p()).epsilon(1e-12));

        // The committed strain is reproduced elastically.
        CHECK(radial.compute_response(eps, alpha).components() ==
              doctest::Approx(sigma).epsilon(1e-12));
    }
}

TEST_CASE("a committed plastic step with shear is reproduced at its strain") {
    using PlRel = J2PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial>;
    const PlRel rel{200000.0, 0.3, 250.0, 1000.0};

    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>()
                    << 4.0e-3, -1.5e-3, -1.0e-3, 1.0e-3, 0.0, 5.0e-4).finished());

    PlRel::InternalVariablesT alpha{};
    const auto trial = rel.compute_response(eps, alpha);
    const Eigen::Vector<double, 6> sigma = trial.components();
    rel.commit(alpha, eps);
    const auto committed = rel.compute_response(eps, alpha);
    const Eigen::Vector<double, 6> sigma_committed = committed.components();

    // The total strain carries engineering shear, so the stored plastic
    // strain must as well for the committed state to reproduce the stress.
    CHECK((sigma_committed - sigma).norm() <= 1e-10 * sigma.norm());
}

TEST_CASE("a custom consistency residual changes the response") {
    using NewtonRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        fall_n::mat::NewtonConsistencyReturnAlgorithm<>>;

    using ShiftedResidualRel = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        fall_n::mat::NewtonConsistencyReturnAlgorithm<
            OffsetConsistencyResidual<5>,
            fall_n::mat::FiniteDifferenceConsistencyJacobian<>>>;

    static_assert(fall_n::mat::ConsistencyResidualPolicy<OffsetConsistencyResidual<5>, ShiftedResidualRel>);

    NewtonRel standard{200.0, 0.3, 0.250, 10.0};
    ShiftedResidualRel shifted{200.0, 0.3, 0.250, 10.0};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0, 0, 0).finished());

    auto sigma_standard = standard.compute_response(eps);
    auto sigma_shifted = shifted.compute_response(eps);
    auto C_standard = standard.tangent(eps);
    auto C_shifted = shifted.tangent(eps);

    const double stress_diff =
        (sigma_standard.components() - sigma_shifted.components()).norm();
    const double tangent_diff = (C_standard - C_shifted).norm();

    CHECK(stress_diff > 1e-6);
    CHECK(tangent_diff > 1e-6);
}

TEST_CASE("generic local Newton solver solves a fixed-size vector problem") {
    static_assert(fall_n::mat::LocalNonlinearProblem<
        AffineTwoEquationProblem,
        DummyLocalRelation,
        AffineTwoEquationProblem::ContextT>);

    DummyLocalRelation relation{};
    AffineTwoEquationProblem problem{};
    fall_n::mat::NewtonLocalSolver<4> solver{};
    AffineTwoEquationProblem::ContextT context;
    context.rhs << 3.0, 1.0;

    const auto result = solver.solve(problem, relation, context);

    // A well-posed 2x2 affine problem converges to (2, 1).
    REQUIRE(result.converged);
    CHECK(std::abs(result.solution[0] - 2.0) < 1e-12);
    CHECK(std::abs(result.solution[1] - 1.0) < 1e-12);
}

TEST_CASE("Newton sub-policies are injectable") {
    DummyLocalRelation relation{};
    AffineTwoEquationProblem problem{};
    AffineTwoEquationProblem::ContextT context;
    context.rhs << 3.0, 1.0;

    fall_n::mat::NewtonLocalSolver<32, fall_n::mat::DefaultLocalLinearSolver, HalfStepControl> half_step_solver{};
    half_step_solver.tolerance_ = 1e-8;
    const auto half_step_result = half_step_solver.solve(problem, relation, context);

    // A custom step-control policy still converges.
    REQUIRE(half_step_result.converged);
    CHECK(std::abs(half_step_result.solution[0] - 2.0) < 1e-6);
    CHECK(std::abs(half_step_result.solution[1] - 1.0) < 1e-6);
    // The damped path needs iterations instead of one exact update.
    CHECK(half_step_result.iterations > 0);
}


// ─── Local Newton stopped at its iteration cap ───────────────────────────────

namespace {

// Scalar return map: stress = trial − Δγ, internal variable α + Δγ, yield
// at 1. The consistency equation is the local problem's own residual.
struct ScalarReturnRelation {
    using StrainVectorT = double;
    using TrialStateT = double;
    using InternalVariablesT = double;

    struct ReturnMapResultT {
        double stress{0.0};
        double tangent{0.0};
        double alpha_new{0.0};
        bool plastic{false};
    };

    [[nodiscard]] double elastic_predictor(double strain, double) const { return strain; }
    [[nodiscard]] double effective_trial(double trial, double) const { return trial; }
    [[nodiscard]] double evaluate_yield_function(double trial, double) const {
        return trial - 1.0;
    }
    [[nodiscard]] ReturnMapResultT make_elastic_result(double trial, double alpha) const {
        return {trial, 1.0, alpha, false};
    }
    [[nodiscard]] double flow_direction(double) const { return 1.0; }
    [[nodiscard]] double evolve_internal_variables(double alpha, double dg, double) const {
        return alpha + dg;
    }
    [[nodiscard]] double hardening_modulus(double) const { return 0.0; }
    [[nodiscard]] double corrected_stress(double trial, double dg, double n) const {
        return trial - dg * n;
    }
    [[nodiscard]] double consistent_tangent(double, double, double, double) const {
        return 0.0;
    }
};

template <typename Relation>
struct ScalarReturnContext {
    double trial{0.0};
    double effective_trial{0.0};
    double alpha{0.0};
    double flow_direction{0.0};
    double trial_overstress{0.0};
};

// r(x) = x³ − 8, root 2, Newton from x = 10.
struct CubicLocalProblem {
    using UnknownT = double;
    using ResidualT = double;
    using JacobianT = double;

    template <typename Relation>
    using ContextT = ScalarReturnContext<Relation>;

    template <typename Relation>
    [[nodiscard]] double initial_guess(const Relation&, const ContextT<Relation>&) const {
        return 10.0;
    }
    template <typename Relation>
    [[nodiscard]] double residual(const Relation&, const ContextT<Relation>&, double x) const {
        return x * x * x - 8.0;
    }
    template <typename Relation>
    [[nodiscard]] double jacobian(const Relation&, const ContextT<Relation>&, double x) const {
        return 3.0 * x * x;
    }
    [[nodiscard]] double residual_norm(double r) const noexcept { return std::abs(r); }
};

// r(x) = 1e6 (x − 2) + 1e-6, root 2 − 1e-12. Doubles near 2 are 2.2e-16
// apart, so |r| cannot drop below about 9e-11: Newton stalls on round-off
// above the 1e-12 tolerance, with corrections of about 1e-16.
struct RoundOffFloorProblem {
    using UnknownT = double;
    using ResidualT = double;
    using JacobianT = double;

    template <typename Relation>
    using ContextT = ScalarReturnContext<Relation>;

    template <typename Relation>
    [[nodiscard]] double initial_guess(const Relation&, const ContextT<Relation>&) const {
        return 10.0;
    }
    template <typename Relation>
    [[nodiscard]] double residual(const Relation&, const ContextT<Relation>&, double x) const {
        return 1.0e6 * (x - 2.0) + 1.0e-6;
    }
    template <typename Relation>
    [[nodiscard]] double jacobian(const Relation&, const ContextT<Relation>&, double) const {
        return 1.0e6;
    }
    [[nodiscard]] double residual_norm(double r) const noexcept { return std::abs(r); }
};

} // namespace

TEST_CASE("a local Newton stopped at its cap is reported instead of accepted") {
    const ScalarReturnRelation relation{};
    const CubicLocalProblem problem{};
    const CubicLocalProblem::ContextT<ScalarReturnRelation> context{};

    // Two Newton steps from 10 leave x = 4.5 with a correction of 1.4.
    const auto stopped = fall_n::mat::NewtonLocalSolver<2>{}.solve(problem, relation, context);
    CHECK_FALSE(stopped.converged);
    CHECK_FALSE(fall_n::mat::local_solve_acceptable(stopped));

    const auto solved = fall_n::mat::NewtonLocalSolver<40>{}.solve(problem, relation, context);
    REQUIRE(solved.converged);
    CHECK(fall_n::mat::local_solve_acceptable(solved));
    CHECK(std::abs(solved.solution - 2.0) < 1e-12);

    // The return map of a trial state reports the capped solve...
    using CappedReturn = fall_n::mat::LocalNonlinearReturnAlgorithm<CubicLocalProblem, fall_n::mat::NewtonLocalSolver<2>>;
    CHECK_THROWS_AS((void)CappedReturn{}.integrate(relation, 3.0, 0.0), fall_n::util::DomainError);

    // ...and the return map of an accepted state (commit) keeps the iterate.
    ScalarReturnRelation::ReturnMapResultT committed{};
    CHECK_NOTHROW(committed = CappedReturn{}.integrate_committed(relation, 3.0, 0.0));
    CHECK(committed.alpha_new == doctest::Approx(stopped.solution));

    // With enough iterations the trial return goes through: Δγ = 2.
    using FullReturn = fall_n::mat::LocalNonlinearReturnAlgorithm<CubicLocalProblem, fall_n::mat::NewtonLocalSolver<40>>;
    const auto returned = FullReturn{}.integrate(relation, 3.0, 0.0);
    CHECK(returned.plastic);
    CHECK(returned.stress == doctest::Approx(1.0));
}

TEST_CASE("a local Newton that stalls on round-off is accepted") {
    const ScalarReturnRelation relation{};
    const RoundOffFloorProblem problem{};
    const RoundOffFloorProblem::ContextT<ScalarReturnRelation> context{};

    const auto result = fall_n::mat::NewtonLocalSolver<20>{}.solve(problem, relation, context);

    // The residual never reaches 1e-12, but the iterate is at the precision
    // of doubles: the iteration is not reported.
    CHECK_FALSE(result.converged);
    CHECK(result.residual_norm < 1.0e-9);
    CHECK(result.newton_correction_norm
          <= fall_n::mat::local_newton_step_tolerance * result.solution_norm);
    CHECK(fall_n::mat::local_solve_acceptable(result));

    using Return = fall_n::mat::LocalNonlinearReturnAlgorithm<RoundOffFloorProblem, fall_n::mat::NewtonLocalSolver<20>>;
    CHECK_NOTHROW((void)Return{}.integrate(relation, 3.0, 0.0));
}
