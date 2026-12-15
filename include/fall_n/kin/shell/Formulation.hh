#pragma once

/// \file
/// Compile-time interface of the kinematic formulations of the flat shell element
/// MITCShellElement: the concept kin::shell::Formulation and the primary template
/// kin::shell::ShellKinematicFormulationTraits.

#include <concepts>

namespace fall_n::kin::shell {

/// Shell kinematic formulation: the two compile-time flags that MITCShellElement reads.
///
/// P::is_linear (bool) selects the code path of the element. When it is true the frame stays at
/// the reference configuration and the local DOFs are T·u. When it is false the element rebuilds
/// the frame with P::update_frame, extracts the local DOFs with the five-argument
/// P::extract_local_dofs and adds P::tension_stiffness to its tangent. P::has_geometric_stiffness
/// (bool) declares whether the formulation contributes a geometric stiffness; the element does
/// not read it. The concept checks only the two flags, not the members make_axes, update_frame,
/// extract_local_dofs and tension_stiffness that the element calls.
///
/// \tparam P  formulation type with the static constexpr flags is_linear and
///            has_geometric_stiffness
template <typename P>
concept Formulation = requires {
    { P::is_linear }   -> std::convertible_to<bool>;
    { P::has_geometric_stiffness } -> std::convertible_to<bool>;
};

/// Formulation kind and scope record of a shell kinematic formulation, one specialization each.
template <typename Policy>
struct ShellKinematicFormulationTraits;

}  // namespace fall_n::kin::shell
