// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Spectral mesh cell, mesh::Spectral<Dim, n...>: a tensor-product cell with its nodes at the
/// Gauss–Lobatto points.

#include <cstddef>

#include <fall_n/geom/SpectralCell.hh>
#include <fall_n/mesh/BoundCell.hh>

namespace fall_n::mesh {

/// Tensor-product cell of a Dim-dimensional space with n_k Gauss–Lobatto nodes on axis k.
///
/// It is the cell of the spectral element method [Patera1984_SpectralElement]: high degree, and
/// a mass matrix that is diagonal without lumping when the rule is gauss::Lobatto with the same
/// counts, which is its rule_type. An explicit analysis of wave propagation is its main use
/// [KomatitschTromp1999_SpectralElement]. mesh::make_box<Spectral<3, n, n, n>> meshes a box with
/// it, and the nodes of any other mesh go at geom::SpectralCell<n...>::reference_nodes, the first
/// axis fastest. With two or three nodes per axis the cell is mesh::Lagrange with those counts.
///
/// \code
/// using Cell = fall_n::mesh::Spectral<3, 5, 5, 5>; // degree 4
/// domain.add_cell<Cell>(Cell::rule_type{}, tag, node_ids);
/// \endcode
///
/// \tparam Dim  dimension of the physical space, 1..3
/// \tparam n    number of nodes along each axis, 2 to 10, one value per axis
template <std::size_t Dim, std::size_t... n>
using Spectral = BoundCell<Dim, geom::SpectralCell<n...>>;

} // namespace fall_n::mesh
