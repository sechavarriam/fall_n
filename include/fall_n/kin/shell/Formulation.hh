// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Compile-time interface of the kinematic formulations of the flat shell element elem::Shell:
/// the concept kin::shell::Formulation.

#include <concepts>

#include <Eigen/Dense>

#include <fall_n/mesh/Cell.hh>

namespace fall_n::kin::shell {

/// Shell kinematic formulation for an element of NumDofs DOFs (6 per node): the members that
/// elem::Shell calls on P, with the types it gives them.
///
/// - `P::is_linear`, convertible to bool, selects the code path of the element.
/// - `P::make_axes(cell)`: the reference frame R₀, a 3 × 3 matrix.
/// - When is_linear is true the frame stays at the reference configuration and the local DOFs
///   are `P::extract_local_dofs<NumDofs>(u, T)`.
/// - When is_linear is false the element rebuilds the frame with
///   `P::update_frame(R₀, cell, u)`, extracts the local DOFs with
///   `P::extract_local_dofs<NumDofs>(u, T, R, R₀, cell)` and adds
///   `P::tension_stiffness<NumDofs>(f_local, T, cell, R)` to its tangent.
///
/// kin::shell::SmallRotation and kin::shell::detail::Corotational model it for 4, 9 and 16
/// nodes. A continuum or beam formulation does not.
///
/// \tparam P        candidate formulation type
/// \tparam NumDofs  number of element DOFs, 6 per node (default 24, four nodes)
template <typename P, int NumDofs = 24>
concept Formulation =
    requires(fall_n::mesh::Cell<3>* cell) {
        { P::is_linear } -> std::convertible_to<bool>;
        { P::make_axes(cell) } -> std::convertible_to<Eigen::Matrix3d>;
    } && ((P::is_linear &&
           requires(const Eigen::Vector<double, NumDofs>& u,
                    const Eigen::Matrix<double, NumDofs, NumDofs>& T) {
               {
                   P::template extract_local_dofs<NumDofs>(u, T)
               } -> std::convertible_to<Eigen::Vector<double, NumDofs>>;
           }) ||
          (!P::is_linear && requires(fall_n::mesh::Cell<3>* cell,
                                     const Eigen::Matrix3d& R,
                                     const Eigen::VectorXd& u_global,
                                     const Eigen::Vector<double, NumDofs>& u,
                                     const Eigen::Matrix<double, NumDofs, NumDofs>& T) {
              { P::update_frame(R, cell, u_global) } -> std::convertible_to<Eigen::Matrix3d>;
              {
                  P::template extract_local_dofs<NumDofs>(u, T, R, R, cell)
              } -> std::convertible_to<Eigen::Vector<double, NumDofs>>;
              {
                  P::template tension_stiffness<NumDofs>(u_global, T, cell, R)
              } -> std::convertible_to<Eigen::Matrix<double, NumDofs, NumDofs>>;
          }));

} // namespace fall_n::kin::shell
