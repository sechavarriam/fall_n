// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The concepts of a work-conjugate pair. KinematicMeasure and ConjugateStress describe a strain
/// and its work-conjugate stress, ConjugatePair binds them and TangentMatrix names the tangent
/// type of a pair [BonetWood2008]. A constitutive space is one such pair (mat/State.hh), and
/// mat::ConstitutiveLaw is the concept of a law on a space.

#include <concepts>
#include <cstddef>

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
    { K::dim } -> std::convertible_to<std::size_t>;
} && requires(const K k, std::size_t i) {
    { k[i] } -> std::convertible_to<double>;
    { k.components() };
} && std::default_initializable<K> && std::copyable<K>;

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
    { t[i] } -> std::convertible_to<double>;
    { t.components() };
} && std::default_initializable<T> && std::copyable<T>;

/// A strain K and a stress T with the same number of components.
///
/// The equal count makes the tangent D square (n × n) and the product σ · δε defined.
/// ConjugatePair<Strain<6>, Stress<6>> holds and ConjugatePair<Strain<3>, Stress<6>> does not.
///
/// \tparam K  strain type
/// \tparam T  stress type
template <typename K, typename T>
concept ConjugatePair =
    KinematicMeasure<K> && ConjugateStress<T> && (K::num_components == T::num_components);

/// Tangent type of a pair, Eigen::Matrix<double, n, n> with n the component count of K and T.
///
/// TangentMatrix<Strain<6>, Stress<6>> is Eigen::Matrix<double, 6, 6>.
///
/// \tparam K  strain type
/// \tparam T  stress type, conjugate to K
template <typename K, typename T>
    requires ConjugatePair<K, T>
using TangentMatrix = Eigen::Matrix<double, K::num_components, T::num_components>;

} // namespace fall_n::mat
