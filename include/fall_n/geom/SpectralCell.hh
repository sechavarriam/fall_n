// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Tensor-product reference cell on [−1, 1]^d with its nodes at the Gauss–Lobatto points,
/// geom::SpectralCell.

#include <array>
#include <cstddef>
#include <utility>

#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/geom/LagrangeBasis.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/util/index.hh>

namespace fall_n::geom {

/// Tensor-product Lagrange reference cell on Ω̂ = [−1, 1]^d with n_k Gauss–Lobatto nodes on axis k.
///
/// The shape functions are the tensor products of one-dimensional Lagrange polynomials of degree
/// n_k − 1, as in LagrangeCell<n...>. They differ in the nodes, which are the points of
/// gauss::Lobatto<n...> instead of equispaced ones. The interpolation stays well conditioned as
/// the degree grows, and the rule of the cell has one point at each node, so N_I(ξ_g) = δ_Ig and
/// the mass matrix is diagonal with nothing lumped [Patera1984_SpectralElement],
/// [KomatitschTromp1999_SpectralElement]. The rule integrates the products of the mass matrix to
/// degree 2 n_k − 3 per axis, one less than they need.
///
/// The numbering of the nodes, the faces, the edges and the corners are those of
/// LagrangeCell<n...>. With two or three nodes per axis the two cells have the same nodes. All
/// data is static and computed at compile time.
///
/// \tparam n  number of nodes along each axis, 2 to 10, one value per axis; their number d is the
///            topological dimension, 1 ≤ d ≤ 3
template <std::size_t... n>
class SpectralCell {
    static_assert(((n >= 2) && ...), "A spectral cell needs both end nodes on every axis");

    /// Lagrange cell with the same counts, whose topology this cell takes.
    using lattice_type = LagrangeCell<n...>;

    /// SpectralCell of a face, from the counts of its free axes.
    template <std::size_t f, std::size_t... k>
    static auto bound_face(std::index_sequence<k...>)
        -> SpectralCell<lattice_type::face_extents(f).free_extents[k]...>;

public:
    /// Topological dimension d.
    static constexpr std::size_t dim = sizeof...(n);
    /// Number of nodes, the product of n.
    static constexpr std::size_t num_nodes = (n * ...);
    /// Number of nodes along each axis.
    static constexpr std::array<std::size_t, dim> extents{n...};

    /// Rule of the cell, with one point at each node in the order of the nodes.
    using rule_type = gauss::Lobatto<n...>;

    /// Natural coordinates ξ̂_I of the nodes, the points of rule_type.
    static constexpr std::array<Point<dim>, num_nodes> reference_nodes = []() consteval {
        std::array<Point<dim>, num_nodes> nodes;
        for (std::size_t i = 0; i < num_nodes; ++i) {
            std::array<double, dim> xi{};
            for (std::size_t k = 0; k < dim; ++k)
                xi[k] = rule_type::xi(i)[k];
            nodes[i] = Point<dim>(xi);
        }
        return nodes;
    }();

    /// Shape functions of the cell, shared by every mesh cell of this type.
    static constexpr LagrangeBasis<n...> basis{gauss::detail::lobatto_points<n>()...};

    /// Tables of the subentities of dimension sub_dim, those of LagrangeCell<n...>.
    ///
    /// \tparam sub_dim  dimension s < d, checked by the requires clause
    template <std::size_t sub_dim>
        requires(sub_dim < dim)
    using subentity_type = typename lattice_type::template subentity_type<sub_dim>;
    /// Faces, the subentities of codimension 1. Face 2a + s lies on ξ_a = −1 for s = 0 and on
    /// ξ_a = +1 for s = 1.
    using faces_type = typename lattice_type::faces_type;
    /// Corners of the cell, its 2^d subentities of dimension 0.
    using corners_type = typename lattice_type::corners_type;

    /// Number of faces, 2d.
    static constexpr std::size_t num_faces = faces_type::count;
    /// Number of corners, 2^d.
    static constexpr std::size_t num_corners = corners_type::count;

    /// Local node indices of face f, in the node order of face_type<f>.
    ///
    /// \param f  face index, f < num_faces (assumed, not checked); a constant expression
    static consteval auto face_nodes(std::size_t f) { return lattice_type::face_nodes(f); }

    /// Reference cell of face f. The end points of a line have none.
    ///
    /// \tparam f  face index, f < num_faces
    template <std::size_t f>
        requires(dim > 1)
    using face_type = decltype(bound_face<f>(std::make_index_sequence<dim - 1>{}));

    /// Stateless cell, constructible only in constant expressions.
    consteval SpectralCell() = default;
    /// Destroys the cell. It owns no resources.
    constexpr ~SpectralCell() = default;
};

} // namespace fall_n::geom
