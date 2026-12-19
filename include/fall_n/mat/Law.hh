#pragma once

/// \file
/// The concepts of a constitutive law. KinematicMeasure and ConjugateStress describe a strain
/// and its work-conjugate stress, and ConjugatePair binds them. Law, LinearLaw, InelasticLaw,
/// DrivenLaw and InjectableLaw are the law tiers, and ShareableLaw tells whether one law object
/// can serve several instances. Stateful, Committing and InitialTangentLaw name the optional
/// members that the instances and the stress updates call when a law has them.
/// initial_tangent is the tangent of a law before any history.
/// TangentMatrix names the tangent type of a pair, and
/// InternalStateOf the internal-variable type of a law. Work-conjugate pairs follow
/// [BonetWood2008] and the commit protocol [SimoHughes1998_ComputationalInelasticity].

#include <concepts>
#include <cstddef>
#include <type_traits>

#include <Eigen/Dense>

namespace fall_n::mat {

/// A strain measure ε, the cause in a constitutive law.
///
/// Every variational formulation starts from a work-conjugate pair, δW_int = ∫ σ : δε dV for a
/// solid [BonetWood2008] and the section resultants against the generalized strains (axial
/// strain, curvatures, shear strains) for beams and shells. A model provides K::num_components
/// and K::dim at compile time, read access k[i] as a double and k.components() with an
/// unconstrained return type (an Eigen expression, a span or a scalar). It is
/// default-constructible and copyable so that storages can keep it. Strain<n>, BeamStrain and
/// ShellStrain model it.
///
/// \tparam K  strain type
template <typename K>
concept KinematicMeasure = requires {
    { K::num_components } -> std::convertible_to<std::size_t>;
    { K::dim }            -> std::convertible_to<std::size_t>;
} && requires(const K k, std::size_t i) {
    { k[i]            } -> std::convertible_to<double>;
    { k.components()  };
} &&
    std::default_initializable<K> &&
    std::copyable<K>;


/// A stress measure σ conjugate to a strain, the effect in a constitutive law.
///
/// A model provides T::num_components at compile time, read access t[i] as a double and
/// t.components(). It is default-constructible and copyable. Stress<n>, BeamResultants and
/// ShellResultants model it. Writing the components is not part of the concept.
///
/// \tparam T  stress type
template <typename T>
concept ConjugateStress = requires {
    { T::num_components } -> std::convertible_to<std::size_t>;
} && requires(const T t, std::size_t i) {
    { t[i]           } -> std::convertible_to<double>;
    { t.components() };
} &&
    std::default_initializable<T> &&
    std::copyable<T>;


/// A strain K and a stress T with the same number of components.
///
/// The equal count makes the tangent D square (n × n) and the product σ · δε defined.
/// ConjugatePair<Strain<6>, Stress<6>> holds and ConjugatePair<Strain<3>, Stress<6>> does not.
///
/// \tparam K  strain type
/// \tparam T  stress type
template <typename K, typename T>
concept ConjugatePair =
    KinematicMeasure<K> &&
    ConjugateStress<T> &&
    (K::num_components == T::num_components);


/// Any constitutive law, linear, hyperelastic, elastoplastic or damaging.
///
/// R declares strain_type and stress_type, which form a ConjugatePair, and tangent_type. On a
/// const law, r.stress(k) returns σ(k) and r.tangent(k) returns D(k) = ∂σ/∂ε at k. The tangent
/// takes the strain because D depends on it for a nonlinear law. A linear law ignores it. Both
/// calls are const because evaluation must not change the law. Internal variables advance only
/// through commit (InelasticLaw, DrivenLaw).
///
/// \tparam R  law type
template <typename R>
concept Law = requires {
    typename R::strain_type;
    typename R::stress_type;
    typename R::tangent_type;
} &&
    ConjugatePair<typename R::strain_type, typename R::stress_type> &&
    requires(const R r, const typename R::strain_type& k) {
        { r.stress(k) } -> std::same_as<typename R::stress_type>;
        { r.tangent(k)          } -> std::same_as<typename R::tangent_type>;
    };


/// A law whose tangent D is constant, a linear elastic law.
///
/// r.tangent() with no argument returns D. It equals tangent(k) for every k (not checked). The
/// response depends on the current strain only, so a stiffness assembled once serves every
/// strain and no history has to be kept.
///
/// \tparam R  law type
template <typename R>
concept LinearLaw =
    Law<R> &&
    requires(const R r) {
        { r.tangent() } -> std::same_as<typename R::tangent_type>;
    };


/// A path-dependent law with internal variables α of type R::state_type.
///
/// r.state() reads the committed α. r.commit(k) accepts the converged strain k and advances α
/// inside the law. stress and tangent read the committed α and never change it. The trial state
/// of a return mapping is computed from the committed history, which changes only at commit
/// [SimoHughes1998_ComputationalInelasticity].
///
/// \tparam R  law type
template <typename R>
concept InelasticLaw =
    Law<R> &&
    requires {
        typename R::state_type;
    } &&
    requires(R r, const R cr, const typename R::strain_type& k) {
        { r.commit(k) };
        { cr.state() } -> std::same_as<const typename R::state_type&>;
    };


/// An inelastic law that also evaluates and commits against an external α.
///
/// stress(k, α) and tangent(k, α) read α on a const law, and commit(α, k) advances α in place.
/// mat::Instance stores α for such a law and passes it in. The law's own state() is not read on
/// that path, so one law object can serve many points.
///
/// \tparam R  law type
template <typename R>
concept DrivenLaw =
    InelasticLaw<R> &&
    requires(const R cr, typename R::state_type& alpha,
             const typename R::state_type& calpha,
             const typename R::strain_type& k) {
        { cr.stress(k, calpha) } -> std::same_as<typename R::stress_type>;
        { cr.tangent(k, calpha) } -> std::same_as<typename R::tangent_type>;
        { cr.commit(alpha, k) };
    };


/// A law or an instance that reads its internal variables through state().
///
/// field_snapshot (Material.hh) writes the fields of that state when its type models
/// FieldSource. Every InelasticLaw models it on a const object, and so does mat::Instance.
///
/// \tparam M  law or instance type, const-qualified for a read-only object
template <typename M>
concept Stateful = requires(M& m) { m.state(); };


/// A law or an instance that accepts a converged value k of type K through commit(k).
///
/// An InelasticLaw commits its strain this way and mat::Instance the strain of its point. The
/// stress updates commit through it a law that keeps its own α, ShareableLaw excludes such a
/// law, and mat::sample_curve drives its site through it.
///
/// \tparam T  law or instance type
/// \tparam K  converged value: a strain type or a kin::Measures
template <typename T, typename K>
concept Committing = requires(T& t, const K& k) { t.commit(k); };


/// A law that one object can serve to several instances.
///
/// A commit at one material point must not change the response at another. The concept holds for
/// a law without commit(k), which has no internal variables to advance, and for a DrivenLaw,
/// whose α lives in each mat::Instance. An inelastic law that keeps α inside itself, such as
/// FiberSection, does not model it.
///
/// \tparam R  law type
template <typename R>
concept ShareableLaw =
    Law<R> &&
    (DrivenLaw<R> ||
     !Committing<R, typename R::strain_type>);


/// A law that gives its tangent D₀ at the virgin point through initial_tangent(), on a const
/// law.
///
/// initial_tangent(law) calls it first. An inelastic law that keeps α inside itself has to
/// model it; FiberSection does.
///
/// \tparam R  law type
template <typename R>
concept InitialTangentLaw = requires(const R& r) {
    { r.initial_tangent() } -> std::same_as<typename R::tangent_type>;
};


/// Tangent D₀ of the virgin point, at zero strain and before any commit.
///
/// A driven law answers with the value-initialized state_type, the α of a new mat::Instance. A
/// law with a member initial_tangent() answers through it. An inelastic law that keeps α inside
/// itself has to provide that member (checked at compile time), because nothing outside it can
/// evaluate the law without its history. Any other law has no history.
///
/// \tparam R  law type
/// \param law  the law. Its own α is not read
/// \return  D₀ [F/L² for a solid, section stiffnesses for a beam or a shell]
template <Law R>
[[nodiscard]] typename R::tangent_type initial_tangent(const R& law)
{
    using strain_type = typename R::strain_type;
    if constexpr (InitialTangentLaw<R>) {
        return law.initial_tangent();
    } else if constexpr (DrivenLaw<R>) {
        return law.tangent(strain_type{}, typename R::state_type{});
    } else {
        static_assert(ShareableLaw<R>,
                      "A law that keeps its history inside itself needs initial_tangent().");
        return law.tangent(strain_type{});
    }
}


/// An inelastic law whose internal variables can be replaced wholesale through r.set_state(α).
///
/// FE² state transfer uses it. The macro model extracts the history of a point, maps it to the
/// local model and injects it before the first local solve.
///
/// \tparam R  law type
template <typename R>
concept InjectableLaw =
    InelasticLaw<R> &&
    requires(R r, const typename R::state_type& alpha) {
        { r.set_state(alpha) };
    };


/// Tangent type of a pair, Eigen::Matrix<double, n, n> with n the component count of K and T.
///
/// TangentMatrix<Strain<6>, Stress<6>> is Eigen::Matrix<double, 6, 6>.
///
/// \tparam K  strain type
/// \tparam T  stress type, conjugate to K
template <typename K, typename T> requires ConjugatePair<K, T>
using TangentMatrix = Eigen::Matrix<double, K::num_components, T::num_components>;


/// Internal-variable type of a law that has none.
struct NoInternalState {};

/// Internal-variable type of R. NoInternalState for a law without state_type.
///
/// \tparam R  law type
template <typename R, typename = void>
struct InternalStateOf {
    /// NoInternalState.
    using type = NoInternalState;
};

/// Internal-variable type of R, R::state_type for a law that declares one.
///
/// \tparam R  law type with state_type
template <typename R>
struct InternalStateOf<R, std::void_t<typename R::state_type>> {
    /// R::state_type.
    using type = typename R::state_type;
};

/// InternalStateOf<R>::type.
template <typename R>
using InternalStateOf_t = typename InternalStateOf<R>::type;

/// True when R declares an internal-variable type (state_type).
///
/// \tparam R  law type
template <typename R>
concept HasSeparatedInternalState =
    !std::same_as<InternalStateOf_t<R>, NoInternalState>;

}  // namespace fall_n::mat
