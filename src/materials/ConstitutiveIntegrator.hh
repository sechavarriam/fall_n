#ifndef FALL_N_CONSTITUTIVE_INTEGRATOR_HH
#define FALL_N_CONSTITUTIVE_INTEGRATOR_HH

#include <concepts>
#include <type_traits>
#include <utility>

#include "DeformationLaw.hh"
#include "local_problem/ContinuumLocalProblem.hh"

// =============================================================================
//  ConstitutiveIntegrator — local integration algorithm at a constitutive site
// =============================================================================
//
//  A ConstitutiveIntegrator is the algorithmic policy injected at the
//  Material<> / ConstitutiveHandle<> boundary.  It acts on a constitutive site
//  (relation + constitutive state) and is therefore the architectural bridge
//  toward a full split:
//
//      ConstitutiveLaw  +  ConstitutiveState  +  ConstitutiveIntegrator
//
//  The current constitutive relations still embed most of their own local
//  integration logic.  This header makes that dependency explicit and keeps the
//  injection point stable so that future return-mapping / substepping /
//  cutting-plane algorithms can be introduced without changing the type-erased
//  Material<> API.
//
//  Contract:
//    compute_response(site, k) -> conjugate response
//    tangent(site, k)          -> algorithmic tangent
//    commit(site, k)           -> evolve local state after convergence
//
// =============================================================================

namespace fall_n::mat {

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
};

namespace detail {

template <typename ConstitutiveSiteT>
inline void commit_storage(
    ConstitutiveSiteT& site,
    const typename ConstitutiveSiteT::strain_type& k)
{
    site.storage().push(k);

    if constexpr (requires { site.storage().commit(); }) {
        site.storage().commit();
    }
}

template <typename ConstitutiveSiteT>
inline void revert_storage(ConstitutiveSiteT& site)
{
    if constexpr (requires { site.storage().revert(); }) {
        site.storage().revert();
    }
}

}  // namespace detail

namespace detail {

template <typename ConstitutiveSiteT>
using RelationType = std::remove_cvref_t<decltype(std::declval<const ConstitutiveSiteT&>().law())>;

template <typename ConstitutiveSiteT, std::size_t dim>
using ContinuumKinematicsT = fall_n::kin::Measures<dim>;

template <typename ConstitutiveSiteT, std::size_t dim>
[[nodiscard]] inline auto continuum_stress(
    const ConstitutiveSiteT& site,
    const ContinuumKinematicsT<ConstitutiveSiteT, dim>& kin)
    -> typename ConstitutiveSiteT::stress_type
{
    if constexpr (requires {
        site.algorithmic_state();
        site.law().stress(kin, site.algorithmic_state());
    }) {
        return site.law().stress(kin, site.algorithmic_state());
    } else if constexpr (requires {
        site.law().stress(kin);
    }) {
        return site.law().stress(kin);
    } else {
        return site.law().stress(
            make_strain<typename ConstitutiveSiteT::strain_type>(kin));
    }
}

template <typename ConstitutiveSiteT, std::size_t dim>
[[nodiscard]] inline auto continuum_tangent(
    const ConstitutiveSiteT& site,
    const ContinuumKinematicsT<ConstitutiveSiteT, dim>& kin)
    -> typename ConstitutiveSiteT::tangent_type
{
    if constexpr (requires {
        site.algorithmic_state();
        site.law().tangent(kin, site.algorithmic_state());
    }) {
        return site.law().tangent(kin, site.algorithmic_state());
    } else if constexpr (requires {
        site.law().tangent(kin);
    }) {
        return site.law().tangent(kin);
    } else {
        return site.law().tangent(
            make_strain<typename ConstitutiveSiteT::strain_type>(kin));
    }
}

template <typename ConstitutiveSiteT>
inline void commit_law(
    ConstitutiveSiteT& site,
    const typename ConstitutiveSiteT::strain_type& k)
{
    if constexpr (requires {
        site.algorithmic_state();
        site.law().commit(site.algorithmic_state(), k);
    }) {
        site.law().commit(site.algorithmic_state(), k);
    } else if constexpr (requires { site.law().commit(k); }) {
        site.law().commit(k);
    }

    commit_storage(site, k);
}

template <typename ConstitutiveSiteT, std::size_t dim>
inline void commit_continuum(
    ConstitutiveSiteT& site,
    const ContinuumKinematicsT<ConstitutiveSiteT, dim>& kin)
{
    if constexpr (requires {
        site.algorithmic_state();
        site.law().commit(site.algorithmic_state(), kin);
    }) {
        site.law().commit(site.algorithmic_state(), kin);
    } else if constexpr (requires { site.law().commit(kin); }) {
        site.law().commit(kin);
    } else {
        auto k = make_strain<typename ConstitutiveSiteT::strain_type>(kin);
        commit_law(site, k);
        return;
    }

    commit_storage(
        site,
        make_strain<typename ConstitutiveSiteT::strain_type>(kin));
}

}  // namespace detail

// ─────────────────────────────────────────────────────────────────────────────
// PassThroughIntegrator
// ─────────────────────────────────────────────────────────────────────────────
//
// Path-independent local evaluation.  The constitutive response and tangent are
// read directly from the constitutive relation; commit is intentionally a no-op
// for backward compatibility with the existing elastic path.
//
// ─────────────────────────────────────────────────────────────────────────────

struct ElasticUpdate {

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::stress_type
    {
        if constexpr (requires {
            site.algorithmic_state();
            site.law().stress(k, site.algorithmic_state());
        }) {
            return site.law().stress(k, site.algorithmic_state());
        } else {
            return site.law().stress(k);
        }
    }

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        if constexpr (requires {
            site.algorithmic_state();
            site.law().tangent(k, site.algorithmic_state());
        }) {
            return site.law().tangent(k, site.algorithmic_state());
        } else {
            return site.law().tangent(k);
        }
    }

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

    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT&,
        const typename ConstitutiveSiteT::strain_type&) const
    {
        // No-op by design: preserves the legacy elastic workflow.
    }

    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    void commit(
        ConstitutiveSiteT&,
        const fall_n::kin::Measures<dim>&) const
    {
        // No-op by design: preserves the legacy elastic workflow.
    }

    template <typename ConstitutiveSiteT>
    void revert(ConstitutiveSiteT&) const
    {
        // No-op: elastic materials have no history to revert.
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// EmbeddedRelationIntegrator
// ─────────────────────────────────────────────────────────────────────────────
//
// Compatibility bridge for the current inelastic path.  The constitutive law
// still owns its local integration/update routine; this integrator simply makes
// that fact explicit and coordinates it with the external constitutive-state
// carrier.
//
// ─────────────────────────────────────────────────────────────────────────────

struct InelasticUpdate {

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::stress_type
    {
        if constexpr (requires {
            site.algorithmic_state();
            site.law().stress(k, site.algorithmic_state());
        }) {
            return site.law().stress(k, site.algorithmic_state());
        } else {
            return site.law().stress(k);
        }
    }

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        if constexpr (requires {
            site.algorithmic_state();
            site.law().tangent(k, site.algorithmic_state());
        }) {
            return site.law().tangent(k, site.algorithmic_state());
        } else {
            return site.law().tangent(k);
        }
    }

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

    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
    {
        detail::commit_law(site, k);
    }

    template <typename ConstitutiveSiteT, std::size_t dim>
        requires (ConstitutiveSiteT::MaterialPolicy::is_continuum &&
                  ConstitutiveSiteT::dim == dim)
    void commit(
        ConstitutiveSiteT& site,
        const fall_n::kin::Measures<dim>& kin) const
    {
        detail::commit_continuum(site, kin);
    }

    template <typename ConstitutiveSiteT>
    void revert(ConstitutiveSiteT& site) const
    {
        if constexpr (requires {
            site.law().revert(site.algorithmic_state());
        }) {
            site.law().revert(site.algorithmic_state());
        }
        detail::revert_storage(site);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// ContinuumLocalProblemIntegrator
// ─────────────────────────────────────────────────────────────────────────────
//
// Compile-time bridge between:
//   - a continuum-aware constitutive site,
//   - a continuum-local nonlinear problem,
//   - an injected local nonlinear solver.
//
// This is the first constitutive-integrator path that consumes the generic
// `ContinuumLocalProblemPolicy` infrastructure at the real `Material<>`
// boundary. If the local problem is not compatible with the relation, the
// integrator falls back to the direct continuum path so that the same wrapper
// can still host elastic or legacy inelastic relations.
//
// ─────────────────────────────────────────────────────────────────────────────

template <
    typename LocalProblemT,
    typename LocalSolverT = Newton<>
>
struct ProblemUpdate {
    [[no_unique_address]] LocalProblemT problem{};
    [[no_unique_address]] LocalSolverT solver{};

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::stress_type
    {
        if constexpr (requires {
            site.algorithmic_state();
            site.law().stress(k, site.algorithmic_state());
        }) {
            return site.law().stress(k, site.algorithmic_state());
        } else {
            return site.law().stress(k);
        }
    }

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        if constexpr (requires {
            site.algorithmic_state();
            site.law().tangent(k, site.algorithmic_state());
        }) {
            return site.law().tangent(k, site.algorithmic_state());
        } else {
            return site.law().tangent(k);
        }
    }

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

    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
    {
        detail::commit_law(site, k);
    }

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
            // The global solver has accepted this state: the commit keeps
            // the local iterate and never throws.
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

    template <typename ConstitutiveSiteT>
    void revert(ConstitutiveSiteT& site) const
    {
        if constexpr (requires {
            site.law().revert(site.algorithmic_state());
        }) {
            site.law().revert(site.algorithmic_state());
        }
        detail::revert_storage(site);
    }
};

// Semantic names
using ElasticConstitutiveIntegrator = ElasticUpdate;
using EmbeddedInelasticConstitutiveIntegrator = InelasticUpdate;

}  // namespace fall_n::mat

#endif // FALL_N_CONSTITUTIVE_INTEGRATOR_HH
