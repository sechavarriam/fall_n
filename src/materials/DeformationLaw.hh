#ifndef FALL_N_MATERIALS_DEFORMATION_LAW_HH
#define FALL_N_MATERIALS_DEFORMATION_LAW_HH

/// \file
/// The law side of the continuum carrier kin::Measures. make_strain builds a law's strain object
/// from the active Voigt strain of a Measures, and the concepts DeformationLaw and
/// DrivenDeformationLaw describe laws that evaluate a Measures directly. They live with the
/// materials because they refine the law concepts of ConstitutiveRelation.hh. Strain and stress
/// measures follow [BonetWood2008].

#include <concepts>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/kin/Measures.hh>
#include "ConstitutiveRelation.hh"

namespace fall_n::mat {

/// A law's strain object built from the active strain of kin, in engineering Voigt form [-].
///
/// When KinematicT has voigt_size<dim>() components the active strain is copied whole. A
/// one-component type receives it through set_components(double), any other type through
/// set_strain(v) or, failing that, set_components(v). A type with another number of components
/// receives the first min(n, voigt_size<dim>()) entries through set_components and zeros in the
/// rest. That branch keeps the erased Measures overloads of Material well-formed for beam and
/// shell spaces and has no mechanical meaning. A beam strain BeamStrain<6, 3> has six
/// components and takes the first branch, again without mechanical meaning. Only continuum
/// strain types give a physical result.
///
/// \tparam KinematicT  strain type modeling KinematicMeasure, with KinematicT::dim == dim and a
///                     writable component interface (checked at compile time)
/// \tparam dim  spatial dimension, modeling fall_n::math::Embeddable
/// \param kin  kinematic carrier of a continuum point
/// \return  the strain object
template <typename KinematicT, std::size_t dim>
    requires (KinematicMeasure<KinematicT> &&
              fall_n::math::Embeddable<dim> &&
              KinematicT::dim == dim)
[[nodiscard]] inline KinematicT make_strain(
    const fall_n::kin::Measures<dim>& kin)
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

/// A law that also evaluates the carrier of a continuum point.
///
/// stress(kin) and tangent(kin) exist on a const law. The law reads the strain kin names and
/// returns the stress measure kin.stress_measure asks for.
///
/// \tparam Relation  law type
template <typename Relation>
concept DeformationLaw =
    Law<Relation> &&
    requires(const Relation r,
             const fall_n::kin::Measures<Relation::space_type::dim>& kin) {
        { r.stress(kin) } -> std::same_as<typename Relation::stress_type>;
        { r.tangent(kin) } -> std::same_as<typename Relation::tangent_type>;
    };

/// A driven law that also evaluates and commits the carrier of a continuum point.
///
/// stress(kin, α) and tangent(kin, α) read the committed internal variables α on a const law,
/// and commit(α, kin) advances α in place for the converged carrier kin.
///
/// \tparam Relation  law type
template <typename Relation>
concept DrivenDeformationLaw =
    DeformationLaw<Relation> &&
    DrivenLaw<Relation> &&
    requires(const Relation r,
             typename Relation::state_type& alpha,
             const typename Relation::state_type& calpha,
             const fall_n::kin::Measures<Relation::space_type::dim>& kin) {
        { r.stress(kin, calpha) } -> std::same_as<typename Relation::stress_type>;
        { r.tangent(kin, calpha) } -> std::same_as<typename Relation::tangent_type>;
        { r.commit(alpha, kin) };
    };

}  // namespace fall_n::mat

#endif // FALL_N_MATERIALS_DEFORMATION_LAW_HH
