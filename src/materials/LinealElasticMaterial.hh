#ifndef FALL_N_MATERIAL_INSTANCE_HH
#define FALL_N_MATERIAL_INSTANCE_HH

#include <memory>

#include "ConstitutiveRelation.hh"
#include "ConstitutiveState.hh"
#include "MaterialStatePolicy.hh"

// Specific relations — needed by convenience aliases at the bottom
#include "constitutive_models/lineal/IsotropicRelation.hh"
#include "constitutive_models/lineal/OrthotropicBimodularConcreteProxy.hh"
#include "constitutive_models/lineal/OrthotropicBilinearConcreteProxy.hh"
#include "constitutive_models/lineal/TimoshenkoBeamSection.hh"
#include "constitutive_models/lineal/MindlinShellSection.hh"
#include "constitutive_models/non_lineal/InelasticRelation.hh"
#include "constitutive_models/non_lineal/ComponentwiseKentParkConcrete3D.hh"
#include "constitutive_models/non_lineal/CyclicCrackBandConcrete3D.hh"
#include "constitutive_models/non_lineal/FixedCrackBandConcrete3D.hh"
#include "constitutive_models/non_lineal/TensileCrackBandDamageConcreteProxy3D.hh"
#include "../continuum/FiniteStrainDamageRelation.hh"

namespace fall_n::mat {

namespace detail {

template <typename Relation, bool HasExternalAlgorithmicState =
    DrivenLaw<Relation>>
struct StateHolder {
};

template <typename Relation>
struct StateHolder<Relation, true> {
    using state_type = typename Relation::state_type;
    state_type state_{};

    [[nodiscard]] constexpr const state_type& state() const noexcept {
        return state_;
    }

    [[nodiscard]] constexpr state_type& state() noexcept {
        return state_;
    }
};

}  // namespace detail

// =============================================================================
//  MaterialInstance<Relation, StatePolicy> / ConstitutiveSite<...>
// =============================================================================
//
//  Universal stateful constitutive-site template.  It wraps:
//    1. a constitutive relation handle,
//    2. per-site kinematic storage,
//    3. optional access to internal variables for inelastic models.
//
//  The legacy class name `MaterialInstance` is kept because it is already used
//  widely across the library.  Semantically, however, this object already
//  lives at the constitutive-site level rather than at the immutable material
//  definition level.
//
//  ─── Template parameters ────────────────────────────────────────────────
//
//    Relation     Constrained by ConstitutiveRelation (Level 1).
//                 Provides KinematicT, ConjugateT, TangentT, and
//                 MaterialPolicyT (the trait bag needed by the
//                 Material<> type-erasure layer).
//
//    StatePolicy  Storage strategy for the kinematic state variable.
//                 Defaults to ElasticState / CommittedState
//                 (single committed/current value).
//                 Use HistoryState for unbounded explicit history, or
//                 CircularHistoryPolicy<N>::Policy for a fixed compile-time
//                 sliding window backed by a circular buffer.
//
//  ─── Conditional API ────────────────────────────────────────────────────
//
//    The interface adapts at compile time according to the concept level
//    satisfied by Relation:
//
//      ConstitutiveRelation (Level 1 — always):
//        compute_response(k) → ConjugateT
//        tangent(k)          → TangentT
//
//      ElasticConstitutiveRelation (Level 2a — if satisfied):
//        C()       → TangentT        (constant tangent, no argument)
//        tangent() → TangentT        (     ""          ""         )
//
//      InelasticConstitutiveRelation (Level 2b — if satisfied):
//        update(k)        — evolve internal variables
//        internal_state() → const InternalVariablesT&
//
//  ─── Relation access ────────────────────────────────────────────────────
//
//    Instead of leaking ad-hoc wrappers (set_elasticity, etc.), the
//    underlying relation is accessible via constitutive_relation():
//
//      mat.constitutive_relation().update_elasticity(210.0, 0.25);
//      mat.constitutive_relation().update_section_stiffness(E, G, A, I, J);
//
//  ─── Universality ──────────────────────────────────────────────────────
//
//    Works uniformly for solids and structural elements:
//
//      MaterialInstance<ContinuumIsotropicRelation>       3D isotropic solid
//      MaterialInstance<ElasticRelation<UniaxialMaterial>> uniaxial bar
//      MaterialInstance<TimoshenkoBeamSection3D>          3D beam section
//      MaterialInstance<VonMisesRelation, HistoryState> explicit unbounded history
//      MaterialInstance<VonMisesRelation,
//                       CircularHistoryPolicy<4>::Policy> fixed 4-step window
//
// =============================================================================

template <Law Relation, template<typename> class StatePolicy = LastStrain>
    requires StrainStorage<StatePolicy, typename Relation::strain_type>
class Instance
    : private detail::StateHolder<Relation> {

public:
    // --- Aliases derived from concepts (not from legacy inheritance) ----------
    //
    //  ConstitutiveSpace — the measure-space descriptor
    //                     (SolidMaterial<6>, BeamMaterial<6,3>, …)
    //                     Required by Material.hh type-erasure layer.
    //
    //  MaterialPolicy    — legacy alias retained for compatibility.
    //
    //  KinematicT      — kinematic measure     (Strain<6>, BeamGeneralizedStrain<6,3>, …)
    //  ConjugateT      — conjugate response    (Stress<6>, BeamSectionForces<6>, …)
    //  TangentT        — tangent operator       (Eigen::Matrix<double, n, n>)
    //  StateVariableT  — what is stored per point (≡ KinematicT for now)
    //

    using space_type = typename Relation::space_type;
    using law_type         = Relation;
    using MaterialPolicy    = space_type;
    using strain_type        = typename Relation::strain_type;
    using stress_type        = typename Relation::stress_type;
    using tangent_type          = typename Relation::tangent_type;
    using StateVariableT    = strain_type;
    using storage_type = ConstitutiveState<StatePolicy, strain_type>;
    using AlgorithmicStateHolderT =
        detail::StateHolder<Relation>;

    static constexpr std::size_t dim            = strain_type::dim;
    static constexpr std::size_t num_components = strain_type::num_components;

private:
    // Per-site kinematic constitutive state.  This semantic layer sits above
    // the low-level storage adapter and is the next staging point toward an
    // eventual explicit separation of law/state/integration algorithm.
    storage_type storage_{};

    // Relation handle.
    //
    // The relation may be shared when the user explicitly builds the site from
    // an external `std::shared_ptr<Relation>`.  Ordinary copy construction of
    // MaterialInstance deep-copies the relation to preserve constitutive-site
    // independence.  That distinction is important: explicit sharing is
    // allowed, implicit sharing by copy is not.
    std::shared_ptr<Relation> law_;

public:
    // ─── Universal interface (ConstitutiveRelation — Level 1) ────────────

    // Compute the conjugate response σ = f(ε) given a kinematic state.
    [[nodiscard]] stress_type stress(const strain_type& k) const {
        if constexpr (DrivenLaw<Relation>) {
            return law_->stress(k, this->algorithmic_state());
        } else {
            return law_->stress(k);
        }
    }

    // Tangent operator ∂σ/∂ε evaluated at a given kinematic state.
    // For linear-elastic materials the argument is ignored, but the signature
    // remains general so that nonlinear materials work transparently.
    [[nodiscard]] tangent_type tangent(const strain_type& k) const {
        if constexpr (DrivenLaw<Relation>) {
            return law_->tangent(k, this->algorithmic_state());
        } else {
            return law_->tangent(k);
        }
    }

    // ─── Elastic-only interface (Level 2a) ──────────────────────────────

    // Constant tangent operator (no kinematic argument).
    // Available only when Relation satisfies ElasticConstitutiveRelation.
    [[nodiscard]] tangent_type C() const
        requires LinearLaw<Relation>
    {
        return law_->tangent();
    }

    [[nodiscard]] tangent_type tangent() const
        requires LinearLaw<Relation>
    {
        return law_->tangent();
    }

    // ─── Inelastic-only interface (Level 2b) ─────────────────────────────

    // Evolve internal state variables given the current kinematic state.
    // This is the "return-mapping" update step:
    //   1. compute_response(k) delivers the trial response   (const)
    //   2. update(k) commits the irreversible state change   (non-const)
    void commit(const strain_type& k)
        requires InelasticLaw<Relation>
    {
        if constexpr (DrivenLaw<Relation>) {
            law_->commit(this->algorithmic_state(), k);
        } else {
            law_->commit(k);
        }
        storage_.push(k);
        if constexpr (requires { storage_.commit(); }) {
            storage_.commit();
        }
    }

    [[nodiscard]] const auto& state() const
        requires InelasticLaw<Relation>
    {
        if constexpr (DrivenLaw<Relation>) {
            return this->algorithmic_state();
        } else {
            return law_->state();
        }
    }

    [[nodiscard]] const auto& algorithmic_state() const noexcept
        requires DrivenLaw<Relation>
    {
        return AlgorithmicStateHolderT::state();
    }

    [[nodiscard]] auto& algorithmic_state() noexcept
        requires DrivenLaw<Relation>
    {
        return AlgorithmicStateHolderT::state();
    }

    // ─── Per-point state access ──────────────────────────────────────────

    [[nodiscard]] const strain_type& strain() const noexcept {
        return storage_.current();
    }

    [[nodiscard]] const storage_type& storage() const noexcept {
        return storage_;
    }

    [[nodiscard]] storage_type& storage() noexcept {
        return storage_;
    }

    void set_strain(const strain_type& e) {
        storage_.push(e);
        if constexpr (requires { storage_.commit(); }) {
            storage_.commit();
        }
    }
    void set_strain(strain_type&& e) {
        storage_.push(std::move(e));
        if constexpr (requires { storage_.commit(); }) {
            storage_.commit();
        }
    }

    // ─── Constitutive relation access ────────────────────────────────────
    //
    //  Provides direct access to the underlying relation for parameter
    //  queries or updates that are specific to a particular relation type.
    //
    //    mat.constitutive_relation().update_elasticity(210.0, 0.25);
    //    mat.constitutive_relation().print_constitutive_parameters();
    //    mat.constitutive_relation().update_section_stiffness(E, G, A, Iy, Iz, J);
    //
    //  This replaces ad-hoc wrappers like set_elasticity(), which leaked
    //  relation-specific details into the material interface.

    [[nodiscard]] const Relation& law() const noexcept { return *law_; }
    [[nodiscard]]       Relation& law()       noexcept { return *law_; }

    [[nodiscard]] std::shared_ptr<const Relation> shared_law() const noexcept {
        return law_;
    }

    [[nodiscard]] std::shared_ptr<const Relation> shared_relation_handle() const noexcept {
        return law_;
    }

    // ─── Constructors ────────────────────────────────────────────────────

    // Perfect-forwarding constructor: builds a private relation in-place for
    // this constitutive site.
    //   e.g. MaterialInstance<ContinuumIsotropicRelation>{200.0, 0.3}
    //        MaterialInstance<TimoshenkoBeamSection3D>{E, G, A, Iy, Iz, J}
    //
    // The constraint `constructible_from` both SFINAE-guards against
    // hijacking copy/move and documents the constructor contract.
    template <typename... Args>
        requires std::constructible_from<Relation, Args...>
    explicit Instance(Args&&... args)
        : law_{std::make_shared<Relation>(std::forward<Args>(args)...)}
    {}

    // Construct from an existing shared relation handle.
    // This is the explicit opt-in path for sharing a read-mostly relation
    // object across several constitutive sites.
    //   auto rel = std::make_shared<ContinuumIsotropicRelation>(200.0, 0.3);
    //   MaterialInstance<ContinuumIsotropicRelation> m1{rel};
    //   MaterialInstance<ContinuumIsotropicRelation> m2{rel}; // shares rel
    explicit Instance(std::shared_ptr<Relation> relation)
        : law_{std::move(relation)}
    {}

    // ─── Special members ─────────────────────────────────────────────────
    //
    //  Copying deep-clones the relation so that the new constitutive site owns
    //  an independent runtime object.  This keeps copy semantics semantically
    //  local and avoids surprising cross-site coupling through implicit
    //  sharing.  Shared relations remain available through the explicit
    //  `std::shared_ptr<Relation>` constructor above.

    Instance()                                      = default;
    ~Instance()                                     = default;

    Instance(const Instance& other)
        : AlgorithmicStateHolderT(static_cast<const AlgorithmicStateHolderT&>(other))
        , storage_(other.storage_)
        , law_(other.law_
            ? std::make_shared<Relation>(*other.law_)
            : nullptr)
    {}

    Instance(Instance&&) noexcept            = default;

    Instance& operator=(const Instance& other) {
        if (this != &other) {
            static_cast<AlgorithmicStateHolderT&>(*this) =
                static_cast<const AlgorithmicStateHolderT&>(other);
            storage_ = other.storage_;
            law_ = other.law_
                ? std::make_shared<Relation>(*other.law_)
                : nullptr;
        }
        return *this;
    }

    Instance& operator=(Instance&&) noexcept = default;
};


// =============================================================================
//  Convenience constrained aliases
// =============================================================================

template <Law R, template<typename> class StatePolicy = LastStrain>
using ConstitutiveSite = Instance<R, StatePolicy>;

template <LinearLaw R>
using ElasticConstitutiveSite = ConstitutiveSite<R, LastStrain>;

template <InelasticLaw R>
using InelasticConstitutiveSite = ConstitutiveSite<R, LastStrain>;

template <InelasticLaw R>
using HistoryTrackingConstitutiveSite = ConstitutiveSite<R, HistoryState>;

template <InelasticLaw R, std::size_t Capacity>
using CircularHistoryConstitutiveSite =
    Instance<R, StrainRing<Capacity>::template store_type>;

template <InelasticLaw R>
using TrialConstitutiveSite = ConstitutiveSite<R, TrialStrain>;

// Legacy aliases kept for backward compatibility.
// Elastic material: single committed/current state
template <LinearLaw R>
using ElasticMaterial = ElasticConstitutiveSite<R>;

// Inelastic material: by default only the committed/current state is stored.
template <InelasticLaw R>
using InelasticMaterial = InelasticConstitutiveSite<R>;

template <InelasticLaw R>
using HistoryTrackedInelasticMaterial = HistoryTrackingConstitutiveSite<R>;

template <InelasticLaw R, std::size_t Capacity>
using CircularHistoryInelasticMaterial = CircularHistoryConstitutiveSite<R, Capacity>;


// =============================================================================
//  Named material aliases — Solids
// =============================================================================

using ContinuumIsotropicElasticMaterial = ElasticMaterial<LinearElastic3D>;
using ContinuumOrthotropicBimodularConcreteProxyMaterial =
    ConstitutiveSite<OrthotropicBimodularConcreteProxy, LastStrain>;
using ContinuumOrthotropicBilinearConcreteProxyMaterial =
    ConstitutiveSite<OrthotropicBilinearConcreteProxy, LastStrain>;
using ContinuumTensileCrackBandDamageConcreteProxyMaterial =
    InelasticMaterial<TensileCrackBandDamageConcreteProxy3D>;
using ContinuumCyclicCrackBandConcreteMaterial =
    InelasticMaterial<CyclicCrackBand3D>;
using ContinuumFixedCrackBandConcreteMaterial =
    InelasticMaterial<FixedCrackBand3D>;
using ContinuumComponentwiseKentParkConcreteMaterial =
    InelasticMaterial<ComponentwiseKentParkConcrete3D>;
using UniaxialIsotropicElasticMaterial  = ElasticMaterial<UniaxialIsotropicRelation>;


// =============================================================================
//  Named material aliases — Beams
// =============================================================================

using TimoshenkoBeamMaterial3D = ElasticMaterial<ElasticSection3D>;
using TimoshenkoBeamMaterial2D = ElasticMaterial<ElasticSection2D>;


// =============================================================================
//  Named material aliases — Shells
// =============================================================================

using MindlinShellMaterial = ElasticMaterial<ElasticShellSection>;


// =============================================================================
//  Named material aliases — Inelastic (J2 Plasticity)
// =============================================================================

using J2PlasticMaterial3D  = InelasticMaterial<J2PlasticityRelation<Solid3D>>;
using J2PlasticMaterial1D  = InelasticMaterial<J2PlasticityRelation<Uniaxial>>;


// =============================================================================
//  Named material aliases — Inelastic (finite-strain continuum damage)
// =============================================================================

using NeoHookeanDamageMaterial3D = InelasticMaterial<NeoHookeanDamage<3>>;
using NeoHookeanDamageMaterial2D = InelasticMaterial<NeoHookeanDamage<2>>;
using SVKDamageMaterial3D        = InelasticMaterial<SVKDamageRelation<3>>;
using SVKDamageMaterial2D        = InelasticMaterial<SVKDamageRelation<2>>;

}  // namespace fall_n::mat


#endif // FALL_N_MATERIAL_INSTANCE_HH
