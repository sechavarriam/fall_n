// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The state of a material point, s = (K, α): the strain measure K together with the internal
/// variables α of the law. ConstitutiveSpace names the conjugate pair (K, T) that a law relates,
/// InternalVariables the type of α, and State the pair itself. The internal variables follow
/// [SimoHughes1998_ComputationalInelasticity].

#include <concepts>
#include <utility>

#include <fall_n/mat/ConjugatePair.hh>

namespace fall_n::mat {

/// The strain K and the work-conjugate stress T that a law relates.
///
/// A space is a tag type with the members strain_type and stress_type, which form a
/// ConjugatePair. The spaces of spaces.hh model it, and so does any other pair, such as a slip
/// and a bond stress on an interface.
///
/// \tparam Space  constitutive space
template <class Space>
concept ConstitutiveSpace = requires {
    typename Space::strain_type;
    typename Space::stress_type;
} && ConjugatePair<typename Space::strain_type, typename Space::stress_type>;

/// Tangent D = ∂T/∂K of a space, a square Eigen matrix.
///
/// \tparam Space  constitutive space
template <ConstitutiveSpace Space>
using SpaceTangent = TangentMatrix<typename Space::strain_type, typename Space::stress_type>;

/// Marks a part that a law does not declare: internal variables, host context, trial data.
struct Absent {
    /// Every Absent equals every other.
    friend constexpr bool operator==(const Absent&, const Absent&) = default;
};

/// The Absent that the points of a law without memory refer to.
inline constexpr Absent absent{};

/// Internal variables α of a law.
///
/// A value of the type is copyable and default constructible, and a value-initialized one is the
/// virgin material. The type owns no resource that a copy would share.
///
/// \tparam Variables  internal-variable type
template <class Variables>
concept InternalVariables = std::semiregular<Variables>;

/// State s = (K, α) of a material point.
///
/// α belongs to the physical state as much as K does: the response to the next increment depends
/// on both.
///
/// \tparam Space      constitutive space
/// \tparam Variables  internal variables α, Absent for a law without memory
template <ConstitutiveSpace Space, InternalVariables Variables>
struct State {
    /// Constitutive space of the point.
    using space_type = Space;
    /// Internal variables α.
    using variables_type = Variables;

    /// Strain K.
    typename Space::strain_type strain{};
    /// Internal variables α.
    Variables variables{};
};

/// State of a point whose law has no memory: the strain alone.
///
/// \tparam Space  constitutive space
template <ConstitutiveSpace Space>
struct State<Space, Absent> {
    /// Constitutive space of the point.
    using space_type = Space;
    /// The law has no internal variables.
    using variables_type = Absent;

    /// Strain K.
    typename Space::strain_type strain{};
};

} // namespace fall_n::mat
