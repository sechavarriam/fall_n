#pragma once

/// \file
/// Stress updates, the policies a Material holds next to its instance to evaluate the stress σ,
/// the tangent D, the commit and the revert of one material point. StressUpdate is the concept.
/// ElasticUpdate and InelasticUpdate call the law directly, and ProblemUpdate solves a local
/// nonlinear problem for a continuum law. KinematicStress, KinematicTangent and KinematicCommit
/// name the updates that read a kin::Measures themselves. The commit follows the return-mapping
/// discipline of [SimoHughes1998_ComputationalInelasticity].

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/mat/ContinuumProblem.hh>
#include <fall_n/mat/StateStorage.hh>

namespace fall_n::mat {

/// A stress update for the instance type ConstitutiveSiteT.
///
/// stress(instance, k) and tangent(instance, k) on a const update and a const instance, and
/// commit(instance, k) and revert(instance) on a mutable instance. Material and MaterialRef
/// require the concept of the update they receive.
///
/// \tparam Integrator  stress update type
/// \tparam ConstitutiveSiteT  instance type with strain_type, stress_type and tangent_type
template <typename Integrator, typename ConstitutiveSiteT>
concept StressUpdate = requires(
    Integrator& integrator, const Integrator& cintegrator,
    ConstitutiveSiteT& site, const ConstitutiveSiteT& csite,
    const typename ConstitutiveSiteT::strain_type& k)
{
    { cintegrator.stress(csite, k) }
        -> std::same_as<typename ConstitutiveSiteT::stress_type>;
    { cintegrator.tangent(csite, k) }
        -> std::same_as<typename ConstitutiveSiteT::tangent_type>;
    { integrator.commit(site, k) };
    { integrator.revert(site) };
};

/// Stress update that evaluates the stress of an instance of type S at a kin::Measures<dim>
/// itself, through stress(instance, kin) on a const update and a const instance.
///
/// Material evaluates a continuum point through it, and through
/// make_strain<strain_type>(kin) otherwise. ElasticUpdate, InelasticUpdate and ProblemUpdate
/// model it for a continuum instance.
///
/// \tparam U    stress update type
/// \tparam S    instance type
/// \tparam dim  spatial dimension of the carrier
template <typename U, typename S, std::size_t dim>
concept KinematicStress =
    requires(const U& u, const S& s, const fall_n::kin::Measures<dim>& kin) {
        u.stress(s, kin);
    };

/// Stress update that evaluates the tangent of an instance of type S at a kin::Measures<dim>
/// itself, through tangent(instance, kin) on a const update and a const instance.
///
/// Material routes the tangent of a continuum point as KinematicStress routes the stress.
///
/// \tparam U    stress update type
/// \tparam S    instance type
/// \tparam dim  spatial dimension of the carrier
template <typename U, typename S, std::size_t dim>
concept KinematicTangent =
    requires(const U& u, const S& s, const fall_n::kin::Measures<dim>& kin) {
        u.tangent(s, kin);
    };

/// Stress update that commits a converged kin::Measures<dim> of an instance of type S itself,
/// through commit(instance, kin) on a const update and a mutable instance.
///
/// Material routes the commit of a continuum point as KinematicStress routes the stress.
///
/// \tparam U    stress update type
/// \tparam S    instance type
/// \tparam dim  spatial dimension of the carrier
template <typename U, typename S, std::size_t dim>
concept KinematicCommit =
    requires(const U& u, S& s, const fall_n::kin::Measures<dim>& kin) {
        u.commit(s, kin);
    };

/// Instance of a driven law whose law returns the α that the instance stores to its committed
/// value, site.law().revert(site.algorithmic_state()), on a mutable instance.
///
/// InelasticUpdate and ProblemUpdate call it from revert when the instance models it; the
/// expression stays whole because algorithmic_state() exists only for a DrivenLaw.
///
/// \tparam S  instance type
template <typename S>
concept RevertingSite = requires(S& site) { site.law().revert(site.algorithmic_state()); };

namespace detail {

/// Stores the committed strain k in the instance's storage and commits it in a trial storage.
///
/// \tparam ConstitutiveSiteT  instance type with storage()
template <typename ConstitutiveSiteT>
inline void commit_storage(
    ConstitutiveSiteT& site,
    const typename ConstitutiveSiteT::strain_type& k)
{
    site.storage().push(k);

    if constexpr (CommittableStorage<decltype(site.storage())>) {
        site.storage().commit();
    }
}

/// Drops a pending trial strain of a trial storage. No effect with the other storages.
///
/// \tparam ConstitutiveSiteT  instance type with storage()
template <typename ConstitutiveSiteT>
inline void revert_storage(ConstitutiveSiteT& site)
{
    if constexpr (RevertibleStorage<decltype(site.storage())>) {
        site.storage().revert();
    }
}

}  // namespace detail

namespace detail {

/// Law type of an instance, without cv and reference.
template <typename ConstitutiveSiteT>
using RelationType = std::remove_cvref_t<decltype(std::declval<const ConstitutiveSiteT&>().law())>;

/// kin::Measures<dim>, the carrier of a continuum point. ConstitutiveSiteT does not enter.
template <typename ConstitutiveSiteT, std::size_t dim>
using ContinuumKinematicsT = fall_n::kin::Measures<dim>;

/// Stress of the law of an instance at x, a strain or a kin::Measures. Nothing changes.
///
/// Every stress update evaluates the law through this function and law_tangent. A driven law
/// receives the α the instance owns, which is the one a commit advances. The choice follows
/// from the tier of the law and not from the overloads it happens to have, so a driven law that
/// lacks the overload does not compile instead of answering from the α inside the law object.
///
/// \tparam ConstitutiveSiteT  instance type
/// \tparam ArgumentT  strain type of the law, or a kin::Measures that the law reads
/// \param site  instance to evaluate
/// \param x  strain or kinematic carrier
/// \return  the stress σ
template <typename ConstitutiveSiteT, typename ArgumentT>
[[nodiscard]] inline auto law_stress(const ConstitutiveSiteT& site, const ArgumentT& x)
    -> typename ConstitutiveSiteT::stress_type
{
    if constexpr (DrivenLaw<RelationType<ConstitutiveSiteT>>) {
        return site.law().stress(x, site.state());
    } else {
        return site.law().stress(x);
    }
}

/// Tangent D of the law of an instance at x, with the α that law_stress reads.
///
/// \tparam ConstitutiveSiteT  instance type
/// \tparam ArgumentT  strain type of the law, or a kin::Measures that the law reads
/// \param site  instance to evaluate
/// \param x  strain or kinematic carrier
/// \return  the tangent D
template <typename ConstitutiveSiteT, typename ArgumentT>
[[nodiscard]] inline auto law_tangent(const ConstitutiveSiteT& site, const ArgumentT& x)
    -> typename ConstitutiveSiteT::tangent_type
{
    if constexpr (DrivenLaw<RelationType<ConstitutiveSiteT>>) {
        return site.law().tangent(x, site.state());
    } else {
        return site.law().tangent(x);
    }
}

/// True when a law evaluates kin::Measures<dim> itself. Any other law receives the strain
/// make_strain<strain_type>(kin).
///
/// A driven law that reads a Measures has to provide stress(kin, α), tangent(kin, α) and
/// commit(α, kin) together (checked at compile time). With an overload missing, the point would
/// ignore the carrier in one of the three operations, or read another α than the committed one.
///
/// \tparam Relation  law type
/// \tparam dim  spatial dimension of the carrier
template <typename Relation, std::size_t dim>
[[nodiscard]] consteval bool reads_measures()
{
    using measures_type = fall_n::kin::Measures<dim>;
    constexpr bool plain =
        requires(const Relation& law, const measures_type& kin) { law.stress(kin); } ||
        requires(const Relation& law, const measures_type& kin) { law.tangent(kin); };

    if constexpr (DrivenLaw<Relation>) {
        using state_type = typename Relation::state_type;
        constexpr bool some =
            plain ||
            requires(Relation& law, const measures_type& kin) { law.commit(kin); } ||
            requires(const Relation& law, const measures_type& kin, const state_type& alpha) {
                law.stress(kin, alpha);
            } ||
            requires(const Relation& law, const measures_type& kin, const state_type& alpha) {
                law.tangent(kin, alpha);
            } ||
            requires(const Relation& law, const measures_type& kin, state_type& alpha) {
                law.commit(alpha, kin);
            };
        constexpr bool all =
            requires(const Relation& law, const measures_type& kin, state_type& alpha,
                     const state_type& committed) {
                law.stress(kin, committed);
                law.tangent(kin, committed);
                law.commit(alpha, kin);
            };
        static_assert(all || !some,
                      "A driven law that reads kin::Measures needs stress(kin, alpha), "
                      "tangent(kin, alpha) and commit(alpha, kin).");
        return all;
    } else {
        constexpr bool all =
            requires(const Relation& law, const measures_type& kin) {
                law.stress(kin);
                law.tangent(kin);
            };
        static_assert(all || !plain,
                      "A law that reads kin::Measures needs both stress(kin) and tangent(kin).");
        return all;
    }
}

/// Stress at a continuum point, of kin when the law reads a kin::Measures and of
/// make_strain<strain_type>(kin) otherwise. Nothing changes.
///
/// \tparam ConstitutiveSiteT  instance type
/// \tparam dim  spatial dimension of the carrier
/// \param site  instance to evaluate
/// \param kin  kinematic carrier of the point
/// \return  the stress σ
template <typename ConstitutiveSiteT, std::size_t dim>
[[nodiscard]] inline auto continuum_stress(
    const ConstitutiveSiteT& site,
    const ContinuumKinematicsT<ConstitutiveSiteT, dim>& kin)
    -> typename ConstitutiveSiteT::stress_type
{
    if constexpr (reads_measures<RelationType<ConstitutiveSiteT>, dim>()) {
        return law_stress(site, kin);
    } else {
        return law_stress(site, make_strain<typename ConstitutiveSiteT::strain_type>(kin));
    }
}

/// Tangent D at a continuum point, routed as continuum_stress is.
///
/// \tparam ConstitutiveSiteT  instance type
/// \tparam dim  spatial dimension of the carrier
/// \param site  instance to evaluate
/// \param kin  kinematic carrier of the point
/// \return  the tangent D
template <typename ConstitutiveSiteT, std::size_t dim>
[[nodiscard]] inline auto continuum_tangent(
    const ConstitutiveSiteT& site,
    const ContinuumKinematicsT<ConstitutiveSiteT, dim>& kin)
    -> typename ConstitutiveSiteT::tangent_type
{
    if constexpr (reads_measures<RelationType<ConstitutiveSiteT>, dim>()) {
        return law_tangent(site, kin);
    } else {
        return law_tangent(site, make_strain<typename ConstitutiveSiteT::strain_type>(kin));
    }
}

/// Commits the converged strain k.
///
/// A driven law advances the stored α through law.commit(α, k). A law that keeps its own α runs
/// law.commit(k). A law without commit is left alone. The storage then keeps k.
///
/// \tparam ConstitutiveSiteT  instance type
/// \param site  instance whose α and stored strain advance
/// \param k  converged strain
template <typename ConstitutiveSiteT>
inline void commit_law(
    ConstitutiveSiteT& site,
    const typename ConstitutiveSiteT::strain_type& k)
{
    if constexpr (DrivenLaw<RelationType<ConstitutiveSiteT>>) {
        site.law().commit(site.algorithmic_state(), k);
    } else if constexpr (Committing<decltype(site.law()), decltype(k)>) {
        site.law().commit(k);
    }

    commit_storage(site, k);
}

/// Commits the converged carrier kin of a continuum point.
///
/// A driven law that reads kin::Measures advances the stored α through law.commit(α, kin) and
/// the storage keeps make_strain<strain_type>(kin). A law that keeps its own α and commits a
/// Measures takes law.commit(kin). Any other law goes through commit_law with
/// make_strain<strain_type>(kin).
///
/// \tparam ConstitutiveSiteT  instance type
/// \tparam dim  spatial dimension of the carrier
/// \param site  instance whose α and stored strain advance
/// \param kin  converged kinematic carrier
template <typename ConstitutiveSiteT, std::size_t dim>
inline void commit_continuum(
    ConstitutiveSiteT& site,
    const ContinuumKinematicsT<ConstitutiveSiteT, dim>& kin)
{
    using law_type = RelationType<ConstitutiveSiteT>;
    const auto k = make_strain<typename ConstitutiveSiteT::strain_type>(kin);

    if constexpr (DrivenLaw<law_type>) {
        if constexpr (reads_measures<law_type, dim>()) {
            site.law().commit(site.algorithmic_state(), kin);
            commit_storage(site, k);
        } else {
            commit_law(site, k);
        }
    } else if constexpr (Committing<decltype(site.law()), decltype(kin)>) {
        site.law().commit(kin);
        commit_storage(site, k);
    } else {
        commit_law(site, k);
    }
}

}  // namespace detail

/// Stress update that evaluates the law directly and commits nothing.
///
/// stress and tangent call the law, with the stored α when the law is driven. commit leaves the
/// instance unchanged, so neither α nor the stored strain moves and strain() keeps the value of
/// the last set_strain. revert does nothing. Meant for laws without internal variables.
struct ElasticUpdate {

    /// Stress σ(k) of the law at strain k.
    ///
    /// \tparam ConstitutiveSiteT  instance type
    /// \param site  instance to evaluate
    /// \param k  strain
    /// \return  the stress
    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::stress_type
    {
        return detail::law_stress(site, k);
    }

    /// Tangent D = ∂σ/∂ε of the law at strain k.
    ///
    /// \tparam ConstitutiveSiteT  instance type
    /// \param site  instance to evaluate
    /// \param k  strain
    /// \return  the tangent
    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        return detail::law_tangent(site, k);
    }

    /// Stress at a continuum point, see detail::continuum_stress. For continuum spaces only.
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
        -> typename ConstitutiveSiteT::stress_type
    {
        return detail::continuum_stress(site, kin);
    }

    /// Tangent at a continuum point, see detail::continuum_tangent. For continuum spaces only.
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        return detail::continuum_tangent(site, kin);
    }

    /// Commits nothing. The instance is left unchanged on purpose.
    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT&,
        const typename ConstitutiveSiteT::strain_type&) const
    {
    }

    /// Commits nothing for a continuum carrier either. For continuum spaces only.
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    void commit(
        ConstitutiveSiteT&,
        const fall_n::kin::Measures<dim>&) const
    {
    }

    /// Does nothing, since this update never commits.
    template <typename ConstitutiveSiteT>
    void revert(ConstitutiveSiteT&) const
    {
    }
};

/// Stress update for a law that integrates its own internal variables.
///
/// stress and tangent call the law, with the stored α when the law is driven. commit advances α
/// through the law and stores the strain (detail::commit_law). revert asks the law to restore α
/// when it offers revert(α) and drops a pending trial strain.
struct InelasticUpdate {

    /// Stress σ(k) of the law at strain k with the committed α.
    ///
    /// \tparam ConstitutiveSiteT  instance type
    /// \param site  instance to evaluate
    /// \param k  strain
    /// \return  the stress
    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::stress_type
    {
        return detail::law_stress(site, k);
    }

    /// Tangent D = ∂σ/∂ε of the law at strain k with the committed α.
    ///
    /// \tparam ConstitutiveSiteT  instance type
    /// \param site  instance to evaluate
    /// \param k  strain
    /// \return  the tangent the law returns, its algorithmic tangent for an inelastic step
    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        return detail::law_tangent(site, k);
    }

    /// Stress at a continuum point, see detail::continuum_stress. For continuum spaces only.
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
        -> typename ConstitutiveSiteT::stress_type
    {
        return detail::continuum_stress(site, kin);
    }

    /// Tangent at a continuum point, see detail::continuum_tangent. For continuum spaces only.
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        return detail::continuum_tangent(site, kin);
    }

    /// Accepts the converged strain k, see detail::commit_law.
    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
    {
        detail::commit_law(site, k);
    }

    /// Accepts the converged carrier kin, see detail::commit_continuum. For continuum spaces
    /// only.
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    void commit(
        ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
    {
        detail::commit_continuum(site, kin);
    }

    /// Restores the committed α through law.revert(α) when the law has it, then drops a pending
    /// trial strain.
    template <typename ConstitutiveSiteT>
    void revert(ConstitutiveSiteT& site) const
    {
        if constexpr (RevertingSite<ConstitutiveSiteT>) {
            site.law().revert(site.algorithmic_state());
        }
        detail::revert_storage(site);
    }
};

/// Stress update that solves a local nonlinear problem R(x) = 0 at a continuum point.
///
/// When LocalProblemT models ContinuumProblem for the law and LocalSolverT can solve it, the
/// kin::Measures overloads run ContinuumLocalIntegrationAlgorithm from the committed α. Each
/// call of stress or tangent solves the local problem again. Otherwise those overloads fall back
/// to the direct evaluation of InelasticUpdate, so the same update can host laws without a local
/// problem. The overloads on a strain always call the law directly.
///
/// \tparam LocalProblemT  local problem (unknowns, residual, Jacobian and the map back to σ, D
///                        and α)
/// \tparam LocalSolverT  nonlinear solver of the local problem, Newton<> by default
template <
    typename LocalProblemT,
    typename LocalSolverT = Newton<>
>
struct ProblemUpdate {
    /// The local problem.
    [[no_unique_address]] LocalProblemT problem{};
    /// The nonlinear solver of the local problem.
    [[no_unique_address]] LocalSolverT solver{};

    /// Stress σ(k) of the law at strain k with the committed α. No local solve.
    ///
    /// \tparam ConstitutiveSiteT  instance type
    /// \param site  instance to evaluate
    /// \param k  strain
    /// \return  the stress
    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::stress_type
    {
        return detail::law_stress(site, k);
    }

    /// Tangent D of the law at strain k with the committed α. No local solve.
    ///
    /// \tparam ConstitutiveSiteT  instance type
    /// \param site  instance to evaluate
    /// \param k  strain
    /// \return  the tangent
    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        return detail::law_tangent(site, k);
    }

    /// Stress at a continuum point from a local solve started at the committed α.
    ///
    /// \tparam ConstitutiveSiteT  instance type of a continuum space whose dim matches
    /// \param site  instance to evaluate. Its α does not change
    /// \param kin  kinematic carrier of the point
    /// \return  the stress of the local solution
    /// \throws fall_n::util::DomainError  when the local solve ends without an acceptable
    ///                                    solution, so the global solver can shorten the step
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
        -> typename ConstitutiveSiteT::stress_type
    {
        using law_type = typename ConstitutiveSiteT::law_type;
        if constexpr (ContinuumProblem<LocalProblemT, law_type> &&
                      ProblemSolver<
                          LocalSolverT,
                          LocalProblemT,
                          law_type,
                          typename LocalProblemT::template context_type<law_type>>) {
            auto result = ContinuumLocalIntegrationAlgorithm<LocalProblemT, LocalSolverT>{
                problem, solver
            }.integrate(site.law(), kin, site.algorithmic_state());
            return result.stress;
        } else {
            return detail::continuum_stress(site, kin);
        }
    }

    /// Tangent at a continuum point from its own local solve started at the committed α.
    ///
    /// \tparam ConstitutiveSiteT  instance type of a continuum space whose dim matches
    /// \param site  instance to evaluate. Its α does not change
    /// \param kin  kinematic carrier of the point
    /// \return  the tangent the problem's finalize returns for the local solution
    /// \throws fall_n::util::DomainError  when the local solve ends without an acceptable
    ///                                    solution
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        using law_type = typename ConstitutiveSiteT::law_type;
        if constexpr (ContinuumProblem<LocalProblemT, law_type> &&
                      ProblemSolver<
                          LocalSolverT,
                          LocalProblemT,
                          law_type,
                          typename LocalProblemT::template context_type<law_type>>) {
            auto result = ContinuumLocalIntegrationAlgorithm<LocalProblemT, LocalSolverT>{
                problem, solver
            }.integrate(site.law(), kin, site.algorithmic_state());
            return result.tangent;
        } else {
            return detail::continuum_tangent(site, kin);
        }
    }

    /// Accepts the converged strain k, see detail::commit_law. No local solve.
    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
    {
        detail::commit_law(site, k);
    }

    /// Accepts the converged carrier kin of a continuum point.
    ///
    /// With a solvable local problem it runs integrate_committed from the committed α, stores
    /// the resulting α and keeps make_strain<strain_type>(kin) in the storage. The global solver
    /// has accepted this state, so this commit never throws and keeps the last local iterate
    /// when the solve stops early. Without one it falls back to detail::commit_continuum.
    ///
    /// \tparam ConstitutiveSiteT  instance type of a continuum space whose dim matches
    /// \param site  instance whose α and stored strain advance
    /// \param kin  converged kinematic carrier
    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    void commit(
        ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
    {
        using law_type = typename ConstitutiveSiteT::law_type;
        if constexpr (ContinuumProblem<LocalProblemT, law_type> &&
                      ProblemSolver<
                          LocalSolverT,
                          LocalProblemT,
                          law_type,
                          typename LocalProblemT::template context_type<law_type>>) {
            auto result = ContinuumLocalIntegrationAlgorithm<LocalProblemT, LocalSolverT>{
                problem, solver
            }.integrate_committed(site.law(), kin, site.algorithmic_state());
            site.algorithmic_state() = result.state;
            detail::commit_storage(
                site,
                make_strain<typename ConstitutiveSiteT::strain_type>(kin));
        } else {
            detail::commit_continuum(site, kin);
        }
    }

    /// Restores the committed α through law.revert(α) when the law has it, then drops a pending
    /// trial strain.
    template <typename ConstitutiveSiteT>
    void revert(ConstitutiveSiteT& site) const
    {
        if constexpr (RevertingSite<ConstitutiveSiteT>) {
            site.law().revert(site.algorithmic_state());
        }
        detail::revert_storage(site);
    }
};

/// Alias of ElasticUpdate.
using ElasticConstitutiveIntegrator = ElasticUpdate;
/// Alias of InelasticUpdate.
using EmbeddedInelasticConstitutiveIntegrator = InelasticUpdate;

}  // namespace fall_n::mat
