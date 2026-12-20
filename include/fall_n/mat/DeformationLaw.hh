// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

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
#include <fall_n/mat/Law.hh>

namespace fall_n::mat {

/// Strain type that takes a single component as a double through set_components(v).
///
/// make_strain fills a one-component strain through it. Strain<1> models it.
///
/// \tparam K  strain type
template <typename K>
concept ScalarSettable = requires(K& s, double v) { s.set_components(v); };

/// Strain type that takes its K::num_components components, in Voigt order, through
/// set_strain(v) with v an Eigen::Vector<double, K::num_components>.
///
/// make_strain prefers it for a strain with the Voigt size of the carrier.
///
/// \tparam K  strain type with num_components
template <typename K>
concept StrainSettable = requires(
    K& s, const Eigen::Vector<double, static_cast<int>(K::num_components)>& v) { s.set_strain(v); };

/// Strain type that takes its K::num_components components, in Voigt order, through
/// set_components(v) with v an Eigen::Vector<double, K::num_components>.
///
/// make_strain uses it for a strain that is no StrainSettable, and to pad a strain of another
/// size.
///
/// \tparam K  strain type with num_components
template <typename K>
concept ComponentSettable =
    requires(K& s, const Eigen::Vector<double, static_cast<int>(K::num_components)>& v) {
        s.set_components(v);
    };

/// A law's strain object built from the active strain of kin, in engineering Voigt form [-].
///
/// When StrainType has voigt_size<dim>() components the active strain is copied whole. A
/// one-component type receives it through set_components(double) (ScalarSettable), any other
/// type through set_strain(v) (StrainSettable) or, failing that, set_components(v)
/// (ComponentSettable). A type with another number of components
/// receives the first min(n, voigt_size<dim>()) entries through set_components and zeros in the
/// rest. That branch keeps the erased Measures overloads of Material well-formed for beam and
/// shell spaces and has no mechanical meaning. A beam strain BeamStrain<6, 3> has six
/// components and takes the first branch, again without mechanical meaning. Only continuum
/// strain types give a physical result.
///
/// \tparam StrainType  strain type modeling KinematicMeasure, with StrainType::dim == dim and a
///                     writable component interface (checked at compile time)
/// \tparam dim  spatial dimension, modeling fall_n::math::Embeddable
/// \param kin  kinematic carrier of a continuum point
/// \return  the strain object
template <typename StrainType, std::size_t dim>
    requires(KinematicMeasure<StrainType> && fall_n::math::Embeddable<dim> &&
             StrainType::dim == dim)
[[nodiscard]] inline StrainType make_strain(const fall_n::kin::Measures<dim>& kin)
{
    StrainType state{};

    if constexpr (StrainType::num_components == fall_n::math::voigt_size<dim>()) {
        if constexpr (StrainType::num_components == 1 && ScalarSettable<StrainType>) {
            state.set_components(kin.active_strain_voigt()(0));
        } else if constexpr (StrainSettable<StrainType>) {
            state.set_strain(kin.active_strain_voigt());
        } else if constexpr (ComponentSettable<StrainType>) {
            state.set_components(kin.active_strain_voigt());
        } else {
            static_assert(sizeof(StrainType) == 0,
                          "StrainType must provide set_strain(v) or set_components(v).");
        }
    } else if constexpr (ComponentSettable<StrainType>) {
        Eigen::Vector<double, static_cast<int>(StrainType::num_components)> padded =
            Eigen::Vector<double, static_cast<int>(StrainType::num_components)>::Zero();
        constexpr auto M = (StrainType::num_components < fall_n::math::voigt_size<dim>())
                               ? StrainType::num_components
                               : fall_n::math::voigt_size<dim>();
        for (std::size_t i = 0; i < M; ++i) {
            padded(static_cast<Eigen::Index>(i)) =
                kin.active_strain_voigt()(static_cast<Eigen::Index>(i));
        }
        state.set_components(padded);
    } else {
        static_assert(sizeof(StrainType) == 0,
                      "StrainType must provide a writable component interface "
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
    requires(const Relation r, const fall_n::kin::Measures<Relation::space_type::dim>& kin) {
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
    DeformationLaw<Relation> && DrivenLaw<Relation> &&
    requires(const Relation r,
             typename Relation::state_type& alpha,
             const typename Relation::state_type& calpha,
             const fall_n::kin::Measures<Relation::space_type::dim>& kin) {
        { r.stress(kin, calpha) } -> std::same_as<typename Relation::stress_type>;
        { r.tangent(kin, calpha) } -> std::same_as<typename Relation::tangent_type>;
        { r.commit(alpha, kin) };
    };

} // namespace fall_n::mat
