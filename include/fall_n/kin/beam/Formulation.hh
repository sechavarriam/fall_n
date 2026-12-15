#pragma once

/// \file
/// Compile-time interface of the kinematic formulations of the 2-node beam element, passed to
/// BeamElement as a template argument: the concept kin::beam::Formulation, the empty history
/// kin::beam::NoState and the primary template kin::beam::BeamKinematicFormulationTraits.

#include <concepts>
#include <cstddef>

namespace fall_n::kin::beam {

/// Compile-time flags that BeamElement requires from a beam formulation P.
///
/// The concept checks only the two flags. BeamElement also uses the following members, which the
/// compiler checks when the element is instantiated (Dim = 2 or 3, n = 6 or 12 element DOFs):
/// - `P::State<Dim>`: history kept between converged steps;
/// - `P::Kinematics<Dim>`: result of `evaluate`, with members `frame` (Axes) and `local` (n DOFs);
/// - `P::make_axes<Dim>(x0, x1)`: reference frame from the reference node positions;
/// - `P::evaluate<Dim>(frame0, state, x0, x1, u)`: kinematics for the global element DOFs u;
/// - `P::global_force<Dim>(k, f_local)`: global internal force from the local one;
/// - `P::global_tangent<Dim>(k, K_local, f_local)`: global tangent from the local tangent and force;
/// - `P::commit<Dim>(state, u)`: update of `State<Dim>` at a converged configuration.
/// The global DOFs of a node are (u_x, u_y, θ_z) in 2D and (u_x, u_y, u_z, θ_x, θ_y, θ_z) in 3D;
/// the local DOFs have the same order, in the local axes.
/// \tparam P formulation type; `P::is_linear` and `P::has_geometric_stiffness` convert to bool.
template <typename P>
concept Formulation = requires {
    { P::is_linear }   -> std::convertible_to<bool>;
    { P::has_geometric_stiffness } -> std::convertible_to<bool>;
};

/// Empty history for formulations that keep none between converged steps.
/// \tparam Dim space dimension, 2 or 3.
template <std::size_t Dim>
struct NoState {};

/// Formulation kind of a beam formulation and its declared support scope for the beam family.
template <typename Policy>
struct BeamKinematicFormulationTraits;

}  // namespace fall_n::kin::beam
