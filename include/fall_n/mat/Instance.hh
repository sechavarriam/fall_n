#pragma once

/// \file
/// mat::Instance, one constitutive law together with the strain stored at a material point and,
/// for a driven law, its internal variables. Also the aliases that pair a law tier with a
/// storage policy (ConstitutiveSite and its refinements) and named instances of the library's
/// laws for solids, beams, shells, J2 plasticity and finite-strain damage. The commit follows
/// the return-mapping discipline of [SimoHughes1998_ComputationalInelasticity].

#include <memory>

#include <fall_n/Error.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/detail/ConstitutiveState.hh>
#include <fall_n/mat/StateStorage.hh>

#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>

namespace fall_n::mat {

namespace detail {

/// Empty base of an Instance whose law is not driven. Such a law keeps α inside itself.
///
/// \tparam Relation  law type
/// \tparam HasExternalAlgorithmicState  true when Relation models DrivenLaw
template <typename Relation, bool HasExternalAlgorithmicState =
    DrivenLaw<Relation>>
struct StateHolder {
};

/// Storage of the committed internal variables α of a driven law. Instance inherits it privately.
///
/// \tparam Relation  law modeling DrivenLaw
template <typename Relation>
struct StateHolder<Relation, true> {
    /// Internal-variable type of the law.
    using state_type = typename Relation::state_type;
    /// Committed internal variables α, value-initialized.
    state_type state_{};

    /// Committed internal variables α.
    [[nodiscard]] constexpr const state_type& state() const noexcept {
        return state_;
    }

    /// Committed internal variables α, mutable.
    [[nodiscard]] constexpr state_type& state() noexcept {
        return state_;
    }
};

/// Placeholder parameter type of a law that declares no parameters_type.
struct NoParameters {};

/// Parameters type of a law: Relation::parameters_type, or NoParameters when the law has none.
///
/// \tparam Relation  law type
template <typename Relation>
struct ParametersOf {
    /// NoParameters.
    using type = NoParameters;
};

/// Parameters type of a law that declares parameters_type.
///
/// \tparam Relation  law type with a member parameters_type
template <typename Relation>
    requires requires { typename Relation::parameters_type; }
struct ParametersOf<Relation> {
    /// Relation::parameters_type.
    using type = typename Relation::parameters_type;
};

}  // namespace detail

/// One constitutive law with the strain stored at one material point and, for a driven law, the
/// committed internal variables α.
///
/// The law sits behind a std::shared_ptr. The forwarding constructor builds a private law and
/// the constructor from a shared_ptr, which takes a ShareableLaw only, shares an existing one on
/// purpose. Copying an instance deep-copies the law, so copies never share it implicitly. Every
/// constructor leaves the instance with a law, and only a move takes it away. For a driven law
/// (DrivenLaw) the instance keeps α and passes it to the law as an argument, and the copy of α
/// inside the law object is not read on that path. Any other inelastic law keeps α inside the
/// law object.
///
/// The members depend on the tier of the law. stress(k), tangent(k) and initial_tangent() exist
/// always, tangent() and C() for a LinearLaw, commit(k) and state() for an InelasticLaw, algorithmic_state() for a
/// DrivenLaw. Here σ and ε are the generalized stress and strain of the law's space and
/// D = ∂σ/∂ε the tangent.
///
/// \tparam Relation  law modeling mat::Law
/// \tparam StatePolicy  storage of the strain, a template modeling StrainStorage for
///                      Relation::strain_type. LastStrain (the default), HistoryState,
///                      StrainRing<n>::store_type or TrialStrain
template <Law Relation, template<typename> class StatePolicy = LastStrain>
    requires StrainStorage<StatePolicy, typename Relation::strain_type>
class Instance
    : private detail::StateHolder<Relation> {

public:
    /// Constitutive space of the law (ContinuumSpace, BeamSpace or ShellSpace).
    using space_type = typename Relation::space_type;
    /// The law type, Relation.
    using law_type         = Relation;
    /// Alias of space_type. The holders of Material.hh and the stress updates read it.
    using MaterialPolicy    = space_type;
    /// Generalized strain ε of the law.
    using strain_type        = typename Relation::strain_type;
    /// Generalized stress σ of the law.
    using stress_type        = typename Relation::stress_type;
    /// Tangent matrix D = ∂σ/∂ε of the law.
    using tangent_type          = typename Relation::tangent_type;
    /// Alias of strain_type, the value type the storage keeps.
    using StateVariableT    = strain_type;
    /// Container of the stored strain, ConstitutiveState<StatePolicy, strain_type>.
    using storage_type = ConstitutiveState<StatePolicy, strain_type>;
    /// Base that holds α for a driven law. Empty for any other law.
    using AlgorithmicStateHolderT =
        detail::StateHolder<Relation>;

    /// Spatial dimension of the strain type.
    static constexpr std::size_t dim            = strain_type::dim;
    /// Number of strain components.
    static constexpr std::size_t num_components = strain_type::num_components;

private:
    /// Stored strain. The policy decides whether it keeps the last value, a history, a ring or a
    /// trial next to a committed value.
    storage_type storage_{};

    /// The law, owned or shared as the constructor decides. Null only in a moved-from instance.
    std::shared_ptr<Relation> law_;

public:
    /// Stress σ(k) of the law at strain k. A driven law reads the stored α. Nothing changes.
    ///
    /// \pre  the instance was not moved from (not checked)
    [[nodiscard]] stress_type stress(const strain_type& k) const {
        if constexpr (DrivenLaw<Relation>) {
            return law_->stress(k, this->algorithmic_state());
        } else {
            return law_->stress(k);
        }
    }

    /// Tangent D = ∂σ/∂ε of the law at strain k. A driven law reads the stored α.
    ///
    /// \pre  the instance was not moved from (not checked)
    [[nodiscard]] tangent_type tangent(const strain_type& k) const {
        if constexpr (DrivenLaw<Relation>) {
            return law_->tangent(k, this->algorithmic_state());
        } else {
            return law_->tangent(k);
        }
    }

    /// Tangent D₀ of the virgin point, at zero strain and before any commit. The stored α and
    /// strain do not enter. See mat::initial_tangent.
    ///
    /// \pre  the instance was not moved from (not checked)
    [[nodiscard]] tangent_type initial_tangent() const {
        return fall_n::mat::initial_tangent(*law_);
    }

    /// Constant tangent D of a linear law. Same as tangent().
    [[nodiscard]] tangent_type C() const
        requires LinearLaw<Relation>
    {
        return law_->tangent();
    }

    /// Constant tangent D of a linear law, with no strain argument.
    [[nodiscard]] tangent_type tangent() const
        requires LinearLaw<Relation>
    {
        return law_->tangent();
    }

    /// Accepts the converged strain k, the one meaning commit has across the library.
    ///
    /// A driven law advances the stored α through law.commit(α, k). Any other inelastic law
    /// takes law.commit(k). The storage then keeps k as the committed strain.
    ///
    /// \param k  converged strain
    void commit(const strain_type& k)
        requires InelasticLaw<Relation>
    {
        if constexpr (DrivenLaw<Relation>) {
            law_->commit(this->algorithmic_state(), k);
        } else {
            law_->commit(k);
        }
        storage_.push(k);
        if constexpr (CommittableStorage<storage_type>) {
            storage_.commit();
        }
    }

    /// Committed internal variables α. The stored copy for a driven law, law.state() otherwise.
    [[nodiscard]] const auto& state() const
        requires InelasticLaw<Relation>
    {
        if constexpr (DrivenLaw<Relation>) {
            return this->algorithmic_state();
        } else {
            return law_->state();
        }
    }

    /// Committed internal variables α of a driven law, the object the law reads in stress,
    /// tangent and commit.
    [[nodiscard]] const auto& algorithmic_state() const noexcept
        requires DrivenLaw<Relation>
    {
        return AlgorithmicStateHolderT::state();
    }

    /// Committed internal variables α of a driven law, mutable for the stress updates and for
    /// state injection.
    [[nodiscard]] auto& algorithmic_state() noexcept
        requires DrivenLaw<Relation>
    {
        return AlgorithmicStateHolderT::state();
    }

    /// Strain the storage holds. With TrialStrain a pending trial wins over the committed value.
    ///
    /// \pre  with HistoryState or a StrainRing storage at least one strain was stored (checked
    ///       by an assertion in debug builds only)
    [[nodiscard]] const strain_type& strain() const noexcept {
        return storage_.current();
    }

    /// The strain container.
    [[nodiscard]] const storage_type& storage() const noexcept {
        return storage_;
    }

    /// The strain container, mutable.
    [[nodiscard]] storage_type& storage() noexcept {
        return storage_;
    }

    /// Stores strain e as the committed strain. Neither α nor the law changes. With TrialStrain
    /// the value is committed at once.
    void set_strain(const strain_type& e) {
        storage_.push(e);
        if constexpr (CommittableStorage<storage_type>) {
            storage_.commit();
        }
    }
    /// Stores strain e by move as the committed strain, as the copying overload does.
    void set_strain(strain_type&& e) {
        storage_.push(std::move(e));
        if constexpr (CommittableStorage<storage_type>) {
            storage_.commit();
        }
    }

    /// The law object, for parameter queries and updates specific to one law type.
    ///
    /// Evaluate the point through stress, tangent and commit of the instance. A driven law
    /// object called without α answers from its own α, which no commit of the instance advances.
    ///
    /// \pre  the instance was not moved from (not checked)
    [[nodiscard]] const Relation& law() const noexcept { return *law_; }
    /// The law object, mutable. A change reaches every instance that shares the law.
    ///
    /// \pre  the instance was not moved from (not checked)
    [[nodiscard]]       Relation& law()       noexcept { return *law_; }

    /// Read-only shared handle to the law. Null only in a moved-from instance.
    [[nodiscard]] std::shared_ptr<const Relation> shared_law() const noexcept {
        return law_;
    }

    /// Same as shared_law().
    [[nodiscard]] std::shared_ptr<const Relation> shared_relation_handle() const noexcept {
        return law_;
    }

    /// Builds a private law in place from args, for example Instance<LinearElastic3D>{E, ν}.
    ///
    /// The constraint keeps this template out of copy and move construction.
    ///
    /// \tparam Args  constructor arguments of Relation
    template <typename... Args>
        requires std::constructible_from<Relation, Args...>
    explicit Instance(Args&&... args)
        : law_{std::make_shared<Relation>(std::forward<Args>(args)...)}
    {}

    /// Builds a private law from its parameters, for a law that declares parameters_type and
    /// takes it alone, for example Instance<MenegottoPinto>{{.E = 200000.0, .fy = 420.0}}.
    ///
    /// \param parameters  parameters of the law
    explicit Instance(const typename detail::ParametersOf<Relation>::type& parameters)
        requires std::constructible_from<
            Relation, const typename detail::ParametersOf<Relation>::type&>
        : law_{std::make_shared<Relation>(parameters)}
    {}

    /// Shares relation with every instance built from the same pointer.
    ///
    /// Exists only for a ShareableLaw. An inelastic law that is not driven keeps α inside the
    /// law object, where a commit of one instance would change it for all sharers.
    ///
    /// \param relation  law to share, not null
    /// \throws fall_n::Error of kind usage when relation is null
    explicit Instance(std::shared_ptr<Relation> relation)
        requires ShareableLaw<Relation>
        : law_{std::move(relation)}
    {
        if (!law_) {
            throw Error{ErrorKind::usage,
                "fall_n::mat::Instance: the shared law is null. Pass a pointer to a "
                "constructed law."};
        }
    }

    /// An instance needs a law, so it has no default constructor, not even for a law that has
    /// one. Those laws start with zero parameters and would answer with zero stress.
    Instance()                                      = delete;
    /// Destroys the storage and releases the law handle.
    ~Instance()                                     = default;

    /// Copies α and the storage and deep-copies the law, so the copy owns its own law even when
    /// other shared one.
    Instance(const Instance& other)
        : AlgorithmicStateHolderT(static_cast<const AlgorithmicStateHolderT&>(other))
        , storage_(other.storage_)
        , law_(other.law_
            ? std::make_shared<Relation>(*other.law_)
            : nullptr)
    {}

    /// Takes the law handle, α and the storage of the source.
    Instance(Instance&&) noexcept            = default;

    /// Copies α and the storage and deep-copies the law, as the copy constructor does.
    /// Self-assignment changes nothing.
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

    /// Takes the law handle, α and the storage of the source.
    Instance& operator=(Instance&&) noexcept = default;
};


/// Alias of Instance<R, StatePolicy>.
template <Law R, template<typename> class StatePolicy = LastStrain>
using ConstitutiveSite = Instance<R, StatePolicy>;

/// Instance of a linear law that stores the last strain.
template <LinearLaw R>
using ElasticConstitutiveSite = ConstitutiveSite<R, LastStrain>;

/// Instance of an inelastic law that stores the last strain.
template <InelasticLaw R>
using InelasticConstitutiveSite = ConstitutiveSite<R, LastStrain>;

/// Instance of an inelastic law that keeps every stored strain.
template <InelasticLaw R>
using HistoryTrackingConstitutiveSite = ConstitutiveSite<R, HistoryState>;

/// Instance of an inelastic law that keeps the last Capacity stored strains.
template <InelasticLaw R, std::size_t Capacity>
using CircularHistoryConstitutiveSite =
    Instance<R, StrainRing<Capacity>::template store_type>;

/// Instance of an inelastic law with a trial strain kept next to the committed one.
template <InelasticLaw R>
using TrialConstitutiveSite = ConstitutiveSite<R, TrialStrain>;

/// Alias of ElasticConstitutiveSite<R>.
template <LinearLaw R>
using ElasticMaterial = ElasticConstitutiveSite<R>;

/// Alias of InelasticConstitutiveSite<R>.
template <InelasticLaw R>
using InelasticMaterial = InelasticConstitutiveSite<R>;

/// Alias of HistoryTrackingConstitutiveSite<R>.
template <InelasticLaw R>
using HistoryTrackedInelasticMaterial = HistoryTrackingConstitutiveSite<R>;

/// Alias of CircularHistoryConstitutiveSite<R, Capacity>.
template <InelasticLaw R, std::size_t Capacity>
using CircularHistoryInelasticMaterial = CircularHistoryConstitutiveSite<R, Capacity>;


/// Instance of the isotropic linear elastic law for 3D solids.
using ContinuumIsotropicElasticMaterial = ElasticMaterial<LinearElastic3D>;
/// Instance of the 3D cyclic crack-band concrete law.
using ContinuumCyclicCrackBandConcreteMaterial =
    InelasticMaterial<CyclicCrackBand3D>;
/// Instance of the 3D fixed crack-band concrete law.
using ContinuumFixedCrackBandConcreteMaterial =
    InelasticMaterial<FixedCrackBand3D>;
/// Instance of the uniaxial isotropic linear elastic law.
using UniaxialIsotropicElasticMaterial  = ElasticMaterial<UniaxialIsotropicRelation>;


/// Instance of the elastic Timoshenko beam section in 3D (six generalized strains).
using TimoshenkoBeamMaterial3D = ElasticMaterial<ElasticSection3D>;
/// Instance of the elastic Timoshenko beam section in 2D (three generalized strains).
using TimoshenkoBeamMaterial2D = ElasticMaterial<ElasticSection2D>;


/// Instance of the elastic Mindlin–Reissner shell section (eight generalized strains).
using MindlinShellMaterial = ElasticMaterial<ElasticShellSection>;


/// Instance of the J2 plasticity law for 3D solids.
using J2PlasticMaterial3D  = InelasticMaterial<J2Plasticity<Solid3D>>;
/// Instance of the J2 plasticity law for the uniaxial space (one strain component).
using J2PlasticMaterial1D  = InelasticMaterial<J2Plasticity<Uniaxial>>;


/// Instance of the finite-strain damage law over a neo-Hookean energy, 3D.
using NeoHookeanDamageMaterial3D = InelasticMaterial<NeoHookeanDamage<3>>;
/// Instance of the finite-strain damage law over a neo-Hookean energy, 2D.
using NeoHookeanDamageMaterial2D = InelasticMaterial<NeoHookeanDamage<2>>;
/// Instance of the finite-strain damage law over a Saint Venant–Kirchhoff energy, 3D.
using SVKDamageMaterial3D        = InelasticMaterial<SVKDamageRelation<3>>;
/// Instance of the finite-strain damage law over a Saint Venant–Kirchhoff energy, 2D.
using SVKDamageMaterial2D        = InelasticMaterial<SVKDamageRelation<2>>;

}  // namespace fall_n::mat
