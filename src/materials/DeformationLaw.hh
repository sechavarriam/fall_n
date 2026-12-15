#ifndef FALL_N_MATERIALS_DEFORMATION_LAW_HH
#define FALL_N_MATERIALS_DEFORMATION_LAW_HH

// =============================================================================
//  DeformationLaw.hh — constitutive laws that read the continuum carrier
// =============================================================================
//
//  The law-side half of continuum/ConstitutiveKinematics.hh: the concepts a law
//  satisfies when it evaluates from ConstitutiveKinematics<dim>, and the helper
//  that builds a law's strain object from that carrier.  It lives with the
//  materials because both pieces need the constitutive-relation concepts.
//
// =============================================================================

#include <concepts>
#include <cstddef>

#include <Eigen/Dense>

#include "../continuum/ConstitutiveKinematics.hh"
#include "ConstitutiveRelation.hh"

namespace continuum {

template <typename KinematicT, std::size_t dim>
    requires (KinematicMeasure<KinematicT> &&
              fall_n::math::Embeddable<dim> &&
              KinematicT::dim == dim)
[[nodiscard]] inline KinematicT make_kinematic_measure(
    const fall_n::kin::ConstitutiveKinematics<dim>& kin)
{
    KinematicT state{};

    if constexpr (KinematicT::num_components == fall_n::math::voigt_size<dim>()) {
        if constexpr (KinematicT::num_components == 1 &&
                      requires(KinematicT s, double v) { s.set_components(v); }) {
            state.set_components(kin.active_strain_voigt()(0));
        }
        else if constexpr (requires(KinematicT s,
                                    const Eigen::Vector<double, static_cast<int>(KinematicT::num_components)>& v) {
            s.set_strain(v);
        }) {
            state.set_strain(kin.active_strain_voigt());
        }
        else if constexpr (requires(KinematicT s,
                                    const Eigen::Vector<double, static_cast<int>(KinematicT::num_components)>& v) {
            s.set_components(v);
        }) {
            state.set_components(kin.active_strain_voigt());
        }
        else {
            static_assert(sizeof(KinematicT) == 0,
                "KinematicT must provide set_strain(v) or set_components(v).");
        }
    }
    else if constexpr (requires(KinematicT s,
                                const Eigen::Vector<double, static_cast<int>(KinematicT::num_components)>& v) {
        s.set_components(v);
    }) {
        // Keep the erased continuum hook well-formed even for structural
        // constitutive spaces that should never consume a continuum carrier.
        // The physically meaningful path is the exact-size branch above.
        Eigen::Vector<double, static_cast<int>(KinematicT::num_components)> padded =
            Eigen::Vector<double, static_cast<int>(KinematicT::num_components)>::Zero();
        constexpr auto M = (KinematicT::num_components < fall_n::math::voigt_size<dim>())
            ? KinematicT::num_components
            : fall_n::math::voigt_size<dim>();
        for (std::size_t i = 0; i < M; ++i) {
            padded(static_cast<Eigen::Index>(i)) = kin.active_strain_voigt()(static_cast<Eigen::Index>(i));
        }
        state.set_components(padded);
    }
    else {
        static_assert(sizeof(KinematicT) == 0,
            "KinematicT must provide a writable component interface "
            "to be built from ContinuumConstitutiveKinematics.");
    }

    return state;
}

template <typename Relation>
concept ContinuumKinematicsAwareConstitutiveRelation =
    ConstitutiveRelation<Relation> &&
    requires(const Relation r,
             const fall_n::kin::ConstitutiveKinematics<Relation::MaterialPolicyT::dim>& kin) {
        { r.compute_response(kin) } -> std::same_as<typename Relation::ConjugateT>;
        { r.tangent(kin) } -> std::same_as<typename Relation::TangentT>;
    };

template <typename Relation>
concept ExternallyStateDrivenContinuumRelation =
    ContinuumKinematicsAwareConstitutiveRelation<Relation> &&
    ExternallyStateDrivenConstitutiveRelation<Relation> &&
    requires(const Relation r,
             typename Relation::InternalVariablesT& alpha,
             const typename Relation::InternalVariablesT& calpha,
             const fall_n::kin::ConstitutiveKinematics<Relation::MaterialPolicyT::dim>& kin) {
        { r.compute_response(kin, calpha) } -> std::same_as<typename Relation::ConjugateT>;
        { r.tangent(kin, calpha) } -> std::same_as<typename Relation::TangentT>;
        { r.commit(alpha, kin) };
    };

} // namespace continuum

#endif // FALL_N_MATERIALS_DEFORMATION_LAW_HH
