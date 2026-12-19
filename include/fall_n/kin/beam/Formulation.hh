#pragma once

/// \file
/// Compile-time interface of the kinematic formulations of the 2-node beam element, passed to
/// elem::Beam as a template argument: the concept kin::beam::Formulation, the empty history
/// kin::beam::NoState and the primary template kin::beam::BeamKinematicFormulationTraits.

#include <concepts>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/kin/beam/Axes.hh>

namespace fall_n::kin::beam {

/// Beam kinematic formulation in Dim dimensions: the members that elem::Beam calls on P, with
/// the types it gives them (n = 6 element DOFs in 2D, 12 in 3D).
///
/// - `P::is_linear`, convertible to bool: when it is false the element also computes the local
///   internal force for the global tangent.
/// - `P::State<Dim>`: history kept between converged steps, default constructible.
/// - `P::Kinematics<Dim>`: result of `evaluate`, with members `frame` (convertible to
///   Axes<Dim>) and `local` (the n local DOFs).
/// - `P::make_axes<Dim>(x0, x1)`: reference frame from the reference node positions.
/// - `P::evaluate<Dim>(frame0, state, x0, x1, u)`: kinematics for the global element DOFs u.
/// - `P::global_force<Dim>(k, f_local)`: global internal force from the local one.
/// - `P::global_tangent<Dim>(k, K_local, f_local)`: global tangent from the local tangent and
///   force.
/// - `P::commit<Dim>(state, u)`: update of `State<Dim>` at a converged configuration.
///
/// The global DOFs of a node are (u_x, u_y, θ_z) in 2D and (u_x, u_y, u_z, θ_x, θ_y, θ_z) in 3D;
/// the local DOFs have the same order, in the local axes. kin::beam::SmallRotation and
/// kin::beam::Corotational model it in 2D and 3D. A continuum or shell formulation does not.
///
/// \tparam P    candidate formulation type
/// \tparam Dim  space dimension, 2 or 3 (default 3)
template <typename P, std::size_t Dim = 3>
concept Formulation =
    (Dim == 2 || Dim == 3) &&
    requires(const Axes<Dim>& frame0,
             typename P::template State<Dim>& state,
             const typename P::template Kinematics<Dim>& k,
             const Eigen::Vector<double, static_cast<int>(Dim)>& x,
             const Eigen::Vector<double, (Dim == 2) ? 6 : 12>& u,
             const Eigen::Matrix<double, (Dim == 2) ? 6 : 12, (Dim == 2) ? 6 : 12>& K_local) {
        { P::is_linear } -> std::convertible_to<bool>;
        requires std::default_initializable<typename P::template State<Dim>>;
        { P::template make_axes<Dim>(x, x) } -> std::convertible_to<Axes<Dim>>;
        { P::template evaluate<Dim>(frame0, state, x, x, u) }
            -> std::same_as<typename P::template Kinematics<Dim>>;
        { k.frame } -> std::convertible_to<Axes<Dim>>;
        { k.local } -> std::convertible_to<Eigen::Vector<double, (Dim == 2) ? 6 : 12>>;
        P::template global_force<Dim>(k, u);
        P::template global_tangent<Dim>(k, K_local, u);
        P::template commit<Dim>(state, u);
    };

/// Empty history for formulations that keep none between converged steps.
/// \tparam Dim space dimension, 2 or 3.
template <std::size_t Dim>
struct NoState {};

/// Formulation kind of a beam formulation and its declared support scope for the beam family.
template <typename Policy>
struct BeamKinematicFormulationTraits;

}  // namespace fall_n::kin::beam
