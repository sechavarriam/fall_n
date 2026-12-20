// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Material gradients ∂N/∂X of the shape functions of a cell at one natural point,
/// kin::material_gradients, the reference gradient every continuum formulation starts from, and
/// the forward declaration of mesh::Cell that the formulations use
/// [bathe2014_FiniteElementProcedures].

#include <array>
#include <cstddef>

#include <Eigen/Dense>

namespace fall_n::mesh {

// Forward declaration: the formulations use mesh::Cell only through a pointer.
template <std::size_t dim>
class Cell;

} // namespace fall_n::mesh

namespace fall_n::kin {

/// Material gradients ∂N/∂X of the shape functions of a cell at one natural point.
///
/// The natural derivatives ∂N_I/∂ξ_k are mapped with the inverse Jacobian of the isoparametric map,
/// ∂N_I/∂X_j = Σ_k (∂N_I/∂ξ_k)(J⁻¹)_kj with J = ∂X/∂ξ [bathe2014_FiniteElementProcedures]. The cell
/// holds the reference coordinates X, so every formulation starts from this reference gradient.
///
/// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
/// \param geo        cell that maps ξ to X; non-owning, not null (not checked)
/// \param num_nodes  number of nodes of the cell, the number of rows of the result
/// \param Xi         natural coordinates ξ of the point [-]
/// \return           num_nodes × dim matrix whose row I is (∂N_I/∂X)ᵀ [1/L]
/// \pre              the cell is full-dimensional and det J ≠ 0 at Xi (not checked)
template <std::size_t dim>
inline Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)> material_gradients(
    fall_n::mesh::Cell<dim>* geo, std::size_t num_nodes, const std::array<double, dim>& Xi)
{
    constexpr auto D = static_cast<int>(dim);
    const auto N = static_cast<Eigen::Index>(num_nodes);

    // Natural derivatives ∂N/∂ξ, num_nodes × dim.
    Eigen::Matrix<double, Eigen::Dynamic, D> dN_dxi(N, D);
    for (std::size_t I = 0; I < num_nodes; ++I)
        for (std::size_t j = 0; j < dim; ++j)
            dN_dxi(static_cast<Eigen::Index>(I), static_cast<Eigen::Index>(j)) =
                geo->shape_derivative(I, j, Xi);

    // J = ∂X/∂ξ, dim × dim for a full-dimensional cell.
    auto J = geo->jacobian(Xi);

    // ∂N/∂X = (∂N/∂ξ) J⁻¹, num_nodes × dim.
    return dN_dxi * J.inverse();
}

} // namespace fall_n::kin
