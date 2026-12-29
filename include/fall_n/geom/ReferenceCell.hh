// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Concept of a reference cell, geom::ReferenceCell: the nodes, the shape functions and the
/// rule that a family of cells shares.

#include <array>
#include <concepts>
#include <cstddef>

#include <fall_n/gauss/Rule.hh>
#include <fall_n/geom/Point.hh>

namespace fall_n::geom {

/// Reference cell Ω̂ of a family of cells: what mesh::BoundCell needs to map it through the
/// positions of its nodes.
///
/// Every member is static, so the cells of a type share them:
/// - `dim` and `num_nodes`, the topological dimension and the number of nodes;
/// - `reference_nodes[a]`, the natural coordinates of node a;
/// - `basis.shape_function(a, xi)` and `basis.shape_derivative(a, j, xi)`, N_a(ξ) and ∂N_a/∂ξ_j;
/// - `rule_type`, the quadrature rule of a cell when the program names none, as for the face of
///   another cell and for mesh::make_box.
///
/// A cell with faces also gives `num_faces`, `face_nodes(f)`, a structure with the local indices
/// `indices` and their number `size`, and `face_type<f>`, the reference cell of face f
/// (mesh::Faceted, mesh::FaceTyped). LagrangeCell, SerendipityCell, SimplexCell and SpectralCell
/// model the concept, and a program adds its own.
///
/// \tparam R  type of the reference cell
template <typename R>
concept ReferenceCell = requires(std::size_t a, const std::array<double, R::dim>& xi) {
    { R::num_nodes } -> std::convertible_to<std::size_t>;
    { R::reference_nodes[a] } -> std::convertible_to<const Point<R::dim>&>;
    { R::basis.shape_function(a, xi) } -> std::convertible_to<double>;
    { R::basis.shape_derivative(a, a, xi) } -> std::convertible_to<double>;
    requires gauss::Rule<typename R::rule_type>;
};

} // namespace fall_n::geom
