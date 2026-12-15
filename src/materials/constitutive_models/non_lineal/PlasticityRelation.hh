#ifndef FN_PLASTICITY_RELATION_HH
#define FN_PLASTICITY_RELATION_HH

#include <cmath>
#include <cstddef>
#include <iostream>
#include <type_traits>

#include <Eigen/Dense>

#include "../../MaterialPolicy.hh"
#include "../../ConstitutiveRelation.hh"

#include "plasticity/PlasticityConcepts.hh"
#include "plasticity/VonMises.hh"
#include "plasticity/IsotropicHardening.hh"
#include "plasticity/AssociatedFlow.hh"
#include "plasticity/YieldFunction.hh"
#include "plasticity/ConsistencyFunction.hh"
#include "plasticity/ReturnAlgorithm.hh"


// =============================================================================
//  PlasticityRelation<Policy, YieldF, Hardening, Flow, YieldFn, ReturnAlg>
// =============================================================================
//
//  Generic rate-independent plasticity model composed from four orthogonal
//  building blocks:
//
//    Policy     — MaterialPolicy (ThreeDimensionalMaterial or UniaxialMaterial)
//    YieldF     — Yield criterion (VonMises, DruckerPrager, ...)
//    Hardening  — Hardening law (LinearIsotropicHardening, Voce, ...)
//    Flow       — Flow rule (AssociatedFlow, NonAssociatedFlow<G>, ...)
//    YieldFn    — Scalar yield-function evaluator
//    ConsistencyResidual / ConsistencyJacobian — local nonlinear equation and
//                 its derivative (through ReturnAlgorithm when needed)
//    ReturnAlg  — Local return / integration algorithm (default:
//                 StandardRadialReturnAlgorithm)
//
//  ─── Constitutive spaces ────────────────────────────────────────────────
//
//    ThreeDimensionalMaterial (N = 6) carries the full stress and strain.
//    UniaxialMaterial (N = 1) is uniaxial stress.  The axial stiffness is E,
//    the equivalent stress is |σ| and the axial plastic strain grows by
//    √(2/3)·Δγ·sign(σ), the increment of the equivalent plastic strain.
//
//    Plane spaces are rejected at compile time.  Plane strain needs the
//    out-of-plane stress, which three Voigt components do not carry, and
//    plane stress needs a return whose flow direction changes during the
//    correction, which the radial return does not provide.
//
//  ─── Composability ──────────────────────────────────────────────────────
//
//  The SAME yield criterion can be integrated with DIFFERENT strategies:
//    Material<3D>{PlasticityRelation<3D, VonMises, ...>{...}, BackwardEuler{}}
//    Material<3D>{PlasticityRelation<3D, VonMises, ...>{...}, CuttingPlane{}}
//
//  DIFFERENT physics from DIFFERENT compositions:
//    PlasticityRelation<3D, VonMises,      LinearIsoHard,   AssociatedFlow>
//    PlasticityRelation<3D, DruckerPrager, VoceHardening,   NonAssociated<DP>>
//    PlasticityRelation<3D, VonMises,      ArmstrongFreder, AssociatedFlow>
//    PlasticityRelation<3D, VonMises,      LinearIsoHard,   AssociatedFlow,
//                      StandardYieldFunction, StandardRadialReturnAlgorithm>
//
//  ─── Backward compatibility ─────────────────────────────────────────────
//
//  The old J2PlasticityRelation<P> is recovered as:
//    using J2PlasticityRelation<P> =
//        PlasticityRelation<P, VonMises, LinearIsotropicHardening, AssociatedFlow>;
//
//  The (E, ν, σ_y0, H) constructor is preserved via a convenience overload.
//
//  ─── Satisfies ──────────────────────────────────────────────────────────
//
//    ConstitutiveRelation (Level 1):
//      compute_response(ε)  → ConjugateT    [const]
//      tangent(ε)           → TangentT      [const]
//
//    InelasticConstitutiveRelation (Level 2b):
//      InternalVariablesT   — PlasticInternalVariables<N, Hardening::StateT>
//      update(ε)            — commit α after global Newton convergence
//      internal_state()     → const InternalVariablesT&
//
//    ExternallyStateDrivenConstitutiveRelation (Level 3):
//      compute_response(ε, α)  → σ
//      tangent(ε, α)           → C_ep
//      commit(α, ε)            — evolve an explicit external α
//
//  ─── Future: hysteretic models ──────────────────────────────────────────
//
//  Kinematic hardening (Armstrong-Frederick, Chaboche) produces a
//  HardeningStateT carrying a backstress tensor β.  The PlasticityRelation
//  shifts the effective deviatoric stress:  s_eff = s − β   before evaluating
//  the yield criterion, enabling the Bauschinger effect and hysteretic loops
//  under cyclic / time-history loading.
//
//  A has_backstress<StateT> trait controls whether the backstress shift is
//  applied, keeping the hot path zero-cost for isotropic-only models.
//
// =============================================================================


// ─── Trait: does a HardeningState carry a backstress tensor? ─────────────────

namespace fall_n::mat::detail {

template <typename StateT>
concept HasBackstress = requires(const StateT& s) {
    { s.backstress } -> std::convertible_to<Eigen::VectorXd>;
};


// ─── PlasticityRelation ─────────────────────────────────────────────────────

}  // namespace fall_n::mat::detail

namespace fall_n::mat {

template <
    class    MaterialPolicy,
    typename YieldF,
    typename Hardening,
    typename Flow = AssociatedFlow,
    typename YieldFn = EquivalentYield,
    typename ReturnAlg = RadialReturn
>
    requires YieldCriterion<YieldF, MaterialPolicy::strain_type::num_components>
          && HardeningLaw<Hardening>
          && FlowRule<Flow, MaterialPolicy::strain_type::num_components, YieldF>
          && YieldFunction<YieldFn,
                                 MaterialPolicy::strain_type::num_components,
                                 YieldF,
                                 Hardening>
class Plasticity {

    static_assert(MaterialPolicy::strain_type::num_components == 6 ||
                  MaterialPolicy::strain_type::num_components == 1,
                  "PlasticityRelation supports the three-dimensional space "
                  "(6 Voigt components) and uniaxial stress (1 component). "
                  "Plane strain needs the out-of-plane stress and plane "
                  "stress a non-radial return, and three Voigt components "
                  "carry neither.");

public:
    // ─── Policy alias ────────────────────────────────────────────────────
    using space_type = MaterialPolicy;

    // ─── Concept-required type aliases (ConstitutiveRelation Level 1) ────
    using strain_type = typename MaterialPolicy::strain_type;
    using stress_type = typename MaterialPolicy::stress_type;
    using tangent_type   = TangentMatrix<strain_type, stress_type>;

    // ─── Inelastic interface type aliases (Level 2b) ─────────────────────
    using HardeningStateT    = typename Hardening::state_type;
    using state_type = PlasticState<
                                   strain_type::num_components,
                                   HardeningStateT>;

    static constexpr std::size_t num_components   = strain_type::num_components;
    static constexpr std::size_t dim = strain_type::dim;

    using trial_type = ElasticTrial<num_components>;
    using vector_type = Eigen::Vector<double, num_components>;

    struct Response {
        vector_type           stress = vector_type::Zero();
        tangent_type                tangent = tangent_type::Zero();
        state_type      state{};
        bool                    plastic{false};
    };

    using response_type = Response;

private:
    // ─── Elastic parameters ──────────────────────────────────────────────
    double E_{0.0};
    double nu_{0.0};
    double G_{0.0};
    double K_bulk_{0.0};
    double lam_{0.0};

    // ─── Elastic stiffness matrix (constant after construction) ──────────
    tangent_type De_ = tangent_type::Zero();

    // ─── Composable building blocks (owned) ──────────────────────────────
    [[no_unique_address]] YieldF    criterion_{};
                          Hardening hardening_{};
    [[no_unique_address]] Flow      flow_{};
    [[no_unique_address]] YieldFn   yield_{};
    [[no_unique_address]] ReturnAlg return_{};

    // ─── Internal state (owned per-instance) ─────────────────────────────
    state_type alpha_{};

    // (Cache removed: const methods are now truly const and thread-safe.
    //  The 2-arg overloads used through MaterialInstance never needed it.)


    // =====================================================================
    //  Voigt tensor utilities (static, depend only on N)
    // =====================================================================

    // Symmetric 4th-order identity  I_sym  (Voigt)
    [[nodiscard]] static tangent_type I_sym() {
        tangent_type I = tangent_type::Zero();
        if constexpr (num_components == 6) {
            for (int i = 0; i < 3; ++i) I(i, i) = 1.0;
            for (int i = 3; i < 6; ++i) I(i, i) = 0.5;
        } else {
            I(0, 0) = 1.0;
        }
        return I;
    }

    // I ⊗ I  in Voigt notation
    [[nodiscard]] static tangent_type I_otimes_I() {
        tangent_type IxI = tangent_type::Zero();
        if constexpr (num_components == 6) {
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    IxI(i, j) = 1.0;
        } else {
            IxI(0, 0) = 1.0;
        }
        return IxI;
    }

    // Deviatoric projector  P_dev = I_sym − (1/3) I⊗I
    [[nodiscard]] static tangent_type P_dev() {
        return I_sym() - (1.0 / 3.0) * I_otimes_I();
    }

    void build_elastic_tangent() {
        if constexpr (num_components == 1) {
            // Uniaxial stress leaves the lateral strains free, so the axial
            // stiffness is E and not λ + 2G.
            De_(0, 0) = E_;
        } else {
            De_ = 2.0 * G_ * I_sym() + lam_ * I_otimes_I();
        }
    }

    [[nodiscard]] static Eigen::Vector<double, num_components> kinematic_components(
        const strain_type& strain)
    {
        if constexpr (num_components == 1) {
            Eigen::Vector<double, 1> out;
            out[0] = strain.components();
            return out;
        } else {
            return strain.components();
        }
    }

    static void assign_conjugate(stress_type& stress,
                                 const Eigen::Vector<double, num_components>& components)
    {
        if constexpr (num_components == 1) {
            stress.set_components(components[0]);
        } else {
            stress.set_components(components);
        }
    }


    // =====================================================================
    //  Deviatoric decomposition
    // =====================================================================

    [[nodiscard]] static Eigen::Vector<double, num_components> deviatoric(
        const Eigen::Vector<double, num_components>& sigma)
    {
        Eigen::Vector<double, num_components> s = sigma;
        if constexpr (num_components == 6) {
            double p = (sigma[0] + sigma[1] + sigma[2]) / 3.0;
            s[0] -= p; s[1] -= p; s[2] -= p;
        }
        // N == 1 (uniaxial stress) keeps the axial stress, whose absolute
        // value VonMises takes as the equivalent stress.
        return s;
    }

    [[nodiscard]] static double hydrostatic(
        const Eigen::Vector<double, num_components>& sigma)
    {
        if constexpr (num_components == 6) {
            return (sigma[0] + sigma[1] + sigma[2]) / 3.0;
        } else {
            return sigma[0] / 3.0;
        }
    }

    // Voigt-weighted deviatoric norm:
    //   ‖s‖² = Σ sᵢ² + 2·Σ sⱼ²   (j = shear indices)
    [[nodiscard]] static double voigt_deviatoric_norm(
        const Eigen::Vector<double, num_components>& s)
    {
        if constexpr (num_components == 6) {
            return std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]
                           + 2.0*(s[3]*s[3] + s[4]*s[4] + s[5]*s[5]));
        } else {
            return std::abs(s[0]);
        }
    }

    // Plastic strain per unit Δγ along the unit flow normal n̂, in the strain
    // Voigt convention (engineering shear) of the total strain it is
    // subtracted from.  In three dimensions n̂ holds tensor components, so
    // its shear components are doubled.  In uniaxial stress the axial
    // component of the three-dimensional unit normal is √(2/3)·sign(σ), so
    // the axial plastic strain grows by √(2/3)·Δγ, the equivalent plastic
    // strain increment that the hardening law applies.
    [[nodiscard]] static vector_type plastic_flow(
        const vector_type& flow_direction)
    {
        if constexpr (num_components == 1) {
            return std::sqrt(2.0 / 3.0) * flow_direction;
        } else {
            vector_type engineering = flow_direction;
            engineering.template tail<3>() *= 2.0;
            return engineering;
        }
    }


    // =====================================================================
    //  Elastic predictor → TrialState
    // =====================================================================

public:

    [[nodiscard]] trial_type elastic_predictor(
        const vector_type& total_strain,
        const state_type& alpha) const
    {
        trial_type trial;
        vector_type elastic_strain =
            total_strain - alpha.plastic_strain;
        trial.stress          = De_ * elastic_strain;
        trial.deviatoric      = deviatoric(trial.stress);
        trial.deviatoric_norm = voigt_deviatoric_norm(trial.deviatoric);
        trial.hydrostatic     = hydrostatic(trial.stress);
        return trial;
    }

    // =====================================================================
    //  Stress vector → TrialState
    // =====================================================================
    //
    //  Rebuild the minimal trial-state bundle from a stress vector alone.
    //  This is used by consistency-residual policies that want to evaluate the
    //  yield function on a corrected stress/state pair without duplicating the
    //  constitutive geometry that already lives in the relation.
    //
    //  The result is the "raw" trial state before any optional backstress
    //  shift.  The caller can still pass it through effective_trial(...)
    //  together with the corresponding algorithmic state.
    //
    // =====================================================================

    [[nodiscard]] trial_type make_trial(
        const vector_type& stress) const
    {
        trial_type trial;
        trial.stress = stress;
        trial.deviatoric = deviatoric(stress);
        trial.deviatoric_norm = voigt_deviatoric_norm(trial.deviatoric);
        trial.hydrostatic = hydrostatic(stress);
        return trial;
    }


    // =====================================================================
    //  Effective trial (kinematic hardening support)
    // =====================================================================
    //
    //  For isotropic hardening:  s_eff = s  (no backstress)
    //  For kinematic hardening:  s_eff = s − β  (shifted by backstress)
    //
    //  The TrialState is rebuilt with the effective deviatoric for yield
    //  evaluation and flow direction computation.  This enables the
    //  Bauschinger effect without modifying the YieldCriterion.

    [[nodiscard]] trial_type effective_trial(
        const trial_type& trial,
        const state_type& alpha) const
    {
        if constexpr (detail::HasBackstress<HardeningStateT>) {
            trial_type eff = trial;
            eff.deviatoric -= alpha.hardening.backstress;
            eff.deviatoric_norm = voigt_deviatoric_norm(eff.deviatoric);
            return eff;
        } else {
            return trial;
        }
    }

public:

    // =====================================================================
    //  Algorithm-support kernel
    // =====================================================================
    //
    //  These methods expose the minimum constitutive kernel required by a local
    //  return algorithm.  They intentionally keep the physics in the relation
    //  while allowing the nonlinear solve / correction strategy to live in an
    //  independent compile-time policy.
    //
    // =====================================================================

    [[nodiscard]] double yield_value(
        const trial_type& trial,
        const state_type& alpha) const
    {
        return yield_.value(criterion_, trial, hardening_, alpha.hardening);
    }

    [[nodiscard]] double hardening_modulus(
        const state_type& alpha) const noexcept
    {
        return hardening_.modulus(alpha.hardening);
    }

    [[nodiscard]] vector_type flow_direction(const trial_type& trial) const {
        return flow_.direction(criterion_, trial);
    }

    // Slope of the overstress along the return, f(Δγ) = f_trial − slope·Δγ
    // for linear hardening.  It is √(2/3)·(3G + H) in three dimensions and
    // √(2/3)·(E + H) in uniaxial stress.
    [[nodiscard]] double consistency_modulus(
        double hardening_modulus) const noexcept
    {
        const double elastic_modulus = (num_components == 1) ? E_ : 3.0 * G_;
        return std::sqrt(2.0 / 3.0) * (elastic_modulus + hardening_modulus);
    }

    [[nodiscard]] double consistency_increment(
        double yield_overstress,
        double hardening_modulus) const noexcept
    {
        return yield_overstress / consistency_modulus(hardening_modulus);
    }

    [[nodiscard]] vector_type corrected_stress(
        const trial_type& trial,
        double delta_gamma,
        const vector_type& flow_direction) const
    {
        if constexpr (num_components == 1) {
            return trial.stress
                 - (E_ * delta_gamma) * plastic_flow(flow_direction);
        } else {
            return trial.stress - (2.0 * G_ * delta_gamma) * flow_direction;
        }
    }

    [[nodiscard]] state_type evolve_state(
        const state_type& alpha,
        double delta_gamma,
        const vector_type& flow_direction) const
    {
        state_type alpha_new = alpha;
        alpha_new.plastic_strain =
            alpha.plastic_strain + delta_gamma * plastic_flow(flow_direction);
        alpha_new.hardening =
            hardening_.evolve(alpha.hardening, delta_gamma);
        return alpha_new;
    }

    [[nodiscard]] tangent_type consistent_tangent(
        [[maybe_unused]] const trial_type& effective_trial_state,
        [[maybe_unused]] double delta_gamma,
        double hardening_modulus,
        [[maybe_unused]] const vector_type& flow_direction) const
    {
        if constexpr (num_components == 1) {
            // In uniaxial stress dσ/dε = E·H / (E + H).
            return tangent_type::Constant(
                E_ * hardening_modulus / (E_ + hardening_modulus));
        } else {
            const double two_G = 2.0 * G_;
            const double s_norm = effective_trial_state.deviatoric_norm;
            const double ratio = (s_norm > 1e-30) ? (delta_gamma / s_norm) : 0.0;
            const double factor_Pdev = two_G * two_G * ratio;
            const double denom_tangent = 2.0 * G_ + (2.0 / 3.0) * hardening_modulus;
            const double factor_nn = two_G * two_G * (ratio - 1.0 / denom_tangent);

            tangent_type nn = flow_direction * flow_direction.transpose();
            return De_ - factor_Pdev * P_dev() + factor_nn * nn;
        }
    }

    [[nodiscard]] response_type elastic_response(
        const trial_type& trial,
        const state_type& alpha) const
    {
        response_type out{};
        out.stress = trial.stress;
        out.tangent = De_;
        out.state = alpha;
        out.plastic = false;
        return out;
    }

private:

    [[nodiscard]] response_type integrate(
        const vector_type& total_strain,
        const state_type& alpha) const
    {
        return return_.integrate(*this, total_strain, alpha);
    }

    // Return map of a state the global solver has accepted. An algorithm
    // whose integrate() reports a local solve that stops early offers
    // integrate_committed(), which keeps the iterate: a commit cannot fail.
    [[nodiscard]] response_type integrate_committed_response(
        const vector_type& total_strain,
        const state_type& alpha) const
    {
        if constexpr (requires {
            return_.integrate_committed(*this, total_strain, alpha);
        }) {
            return return_.integrate_committed(*this, total_strain, alpha);
        } else {
            return return_.integrate(*this, total_strain, alpha);
        }
    }

public:

    // =====================================================================
    //  ConstitutiveRelation interface (Level 1) — const
    // =====================================================================

    [[nodiscard]] stress_type stress(
        const strain_type& strain,
        const state_type& alpha) const
    {
        stress_type stress;
        assign_conjugate(stress, integrate(kinematic_components(strain), alpha).stress);
        return stress;
    }

    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& alpha) const
    {
        return integrate(kinematic_components(strain), alpha).tangent;
    }

    void commit(state_type& alpha, const strain_type& strain) const {
        alpha = integrate_committed_response(kinematic_components(strain), alpha).state;
    }

    [[nodiscard]] stress_type stress(const strain_type& strain) const {
        const auto strain_vec = kinematic_components(strain);
        auto result = integrate(strain_vec, alpha_);
        stress_type stress{};
        assign_conjugate(stress, result.stress);
        return stress;
    }

    [[nodiscard]] tangent_type tangent(const strain_type& strain) const {
        const auto strain_vec = kinematic_components(strain);
        return integrate(strain_vec, alpha_).tangent;
    }

    // =====================================================================
    //  InelasticConstitutiveRelation interface (Level 2b) — non-const
    // =====================================================================

    void commit(const strain_type& strain) {
        commit(alpha_, strain);
    }

    [[nodiscard]] const state_type& state() const {
        return alpha_;
    }


    // =====================================================================
    //  Component accessors
    // =====================================================================

    [[nodiscard]] const YieldF&    yield_criterion()  const noexcept { return criterion_; }
    [[nodiscard]] const Hardening& hardening()    const noexcept { return hardening_; }
    [[nodiscard]] const Flow&      flow()        const noexcept { return flow_; }
    [[nodiscard]] const YieldFn&   yield()   const noexcept { return yield_; }
    [[nodiscard]] const ReturnAlg& return_mapping() const noexcept { return return_; }


    // =====================================================================
    //  Parameter accessors
    // =====================================================================

    [[nodiscard]] double young_modulus()        const noexcept { return E_; }
    [[nodiscard]] double poisson_ratio()        const noexcept { return nu_; }
    [[nodiscard]] double shear_modulus()        const noexcept { return G_; }
    [[nodiscard]] double bulk_modulus()         const noexcept { return K_bulk_; }
    [[nodiscard]] const tangent_type& elastic_tangent() const noexcept { return De_; }

    [[nodiscard]] double yield_stress(
        const state_type& alpha) const noexcept
    {
        return hardening_.yield_stress(alpha.hardening);
    }

    [[nodiscard]] double yield_stress() const noexcept {
        return yield_stress(alpha_);
    }

    [[nodiscard]] double initial_yield_stress() const noexcept {
        return hardening_.yield_stress(HardeningStateT{});
    }

    // Backward-compat for J2PlasticityRelation
    [[nodiscard]] double hardening_modulus() const noexcept {
        return hardening_.modulus(alpha_.hardening);
    }


    // =====================================================================
    //  Constructors
    // =====================================================================

    // Full constructor: elastic params + constituent objects
    constexpr Plasticity(
        double E, double nu,
        Hardening hardening,
        YieldF yield = YieldF{},
        Flow   flow  = Flow{},
        YieldFn yield_function = YieldFn{},
        ReturnAlg return_algorithm = ReturnAlg{})
        : E_{E}, nu_{nu},
          G_{E / (2.0 * (1.0 + nu))},
          K_bulk_{E / (3.0 * (1.0 - 2.0 * nu))},
          lam_{nu * E / ((1.0 + nu) * (1.0 - 2.0 * nu))},
          criterion_{std::move(yield)},
          hardening_{std::move(hardening)},
          flow_{std::move(flow)},
          yield_{std::move(yield_function)},
          return_{std::move(return_algorithm)}
    {
        build_elastic_tangent();
    }

    // Backward-compat: (E, ν, σ_y0, H) — available when Hardening is
    // constructible from two doubles (e.g., LinearIsotropicHardening{σ_y0, H})
    // and YieldF, Flow are default-constructible (e.g., VonMises{}, AssociatedFlow{}).
    constexpr Plasticity(double E, double nu, double sigma_y0, double H)
        requires std::constructible_from<Hardening, double, double>
              && std::default_initializable<YieldF>
              && std::default_initializable<Flow>
        : Plasticity(E, nu, Hardening{sigma_y0, H})
    {}

    constexpr Plasticity() = default;
    ~Plasticity() = default;

    // Internal state is per-point, so copy/move are meaningful
    Plasticity(const Plasticity&)               = default;
    Plasticity(Plasticity&&) noexcept           = default;
    Plasticity& operator=(const Plasticity&)    = default;
    Plasticity& operator=(Plasticity&&) noexcept = default;


    // =====================================================================
    //  Diagnostics
    // =====================================================================

    void print_constitutive_parameters() const {
        std::cout << "=== PlasticityRelation ===" << std::endl;
        std::cout << "E  = " << E_  << ",  ν = " << nu_ << std::endl;
        std::cout << "G  = " << G_  << ",  K = " << K_bulk_ << std::endl;
        std::cout << "σ_y(current) = " << yield_stress() << std::endl;
        if constexpr (requires { alpha_.eps_bar_p(); }) {
            std::cout << "ε̄^p = " << alpha_.eps_bar_p() << std::endl;
        }
    }
};


// =============================================================================
//  Static concept verification
// =============================================================================

// AssociatedFlow + VonMises (full FlowRule check)
static_assert(
    FlowRule<AssociatedFlow, 6, VonMises>,
    "AssociatedFlow must satisfy FlowRule<6, VonMises>");
static_assert(
    FlowRule<AssociatedFlow, 3, VonMises>,
    "AssociatedFlow must satisfy FlowRule<3, VonMises>");

// Full PlasticityRelation concept conformance
using J2_3D_Check_ = Plasticity<
    Solid3D, VonMises, LinearIsotropicHardening, AssociatedFlow>;

static_assert(
    ReturnMapping<RadialReturn, J2_3D_Check_>,
    "StandardRadialReturnAlgorithm must satisfy ReturnAlgorithmPolicy for J2");

static_assert(
    Law<J2_3D_Check_>,
    "PlasticityRelation<3D, VonMises, LinearIsoHard, Assoc> "
    "must satisfy ConstitutiveRelation");

static_assert(
    InelasticLaw<J2_3D_Check_>,
    "PlasticityRelation<3D, VonMises, LinearIsoHard, Assoc> "
    "must satisfy InelasticConstitutiveRelation");

static_assert(
    DrivenLaw<J2_3D_Check_>,
    "PlasticityRelation<3D, VonMises, LinearIsoHard, Assoc> "
    "must satisfy ExternallyStateDrivenConstitutiveRelation");

}  // namespace fall_n::mat


#endif // FN_PLASTICITY_RELATION_HH
