// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Mesh cell of any reference cell bound to its nodes, mesh::BoundCell<Dim, Reference>.

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <span>
#include <utility>

#include <petscsystypes.h>

#include <Eigen/Dense>

#include <fall_n/geom/Point.hh>
#include <fall_n/geom/ReferenceCell.hh>
#include <fall_n/math/Embeddable.hh>

namespace fall_n::mesh {

/// Reference cell mapped into a Dim-dimensional physical space through the positions of its nodes.
///
/// The map is isoparametric [Hughes2000_FEMlinearStaticDynamic],
///
///     x(ξ) = Σ_a N_a(ξ) x_a,    J(ξ) = ∂x/∂ξ = Σ_a x_a ⊗ ∇_ξ N_a(ξ),
///
/// with the shape functions N_a of Reference. The class adds a family of cells to the library
/// from its reference cell alone: mesh::Spectral is BoundCell over geom::SpectralCell, and a
/// program does the same with a reference cell of its own. mesh::Cell erases the type of the
/// class together with a quadrature rule, as it does for mesh::Lagrange.
///
/// bind_point binds a node to its position. The cell stores a non-owning pointer, so the point
/// must outlive the cell and stay at the same address.
///
/// \tparam Dim        dimension of the physical space, 1..3
/// \tparam Reference  reference cell; models geom::ReferenceCell, with 1 ≤ Reference::dim ≤ Dim
template <std::size_t Dim, geom::ReferenceCell Reference>
    requires(fall_n::math::Embeddable<Dim> && Reference::dim > 0 && Reference::dim <= Dim)
class BoundCell {
public:
    /// Reference cell Ω̂ with its nodes, basis and faces. Its members are static.
    using cell_type = Reference;
    /// Quadrature rule of the cell when the program names none.
    using rule_type = typename Reference::rule_type;

    /// Dimension of the physical space, Dim.
    static constexpr std::size_t dim = Dim;
    /// Topological dimension of the cell: 1 line, 2 surface, 3 volume.
    static constexpr std::size_t tdim = Reference::dim;
    /// Number of nodes of the cell.
    static constexpr std::size_t num_nodes = Reference::num_nodes;

    /// Cell of face f, bound to a space of the same dimension. It exists when the reference cell
    /// gives face_type<f>.
    ///
    /// \tparam f  face index, f < Reference::num_faces
    /// \tparam R  Reference, a parameter so that a reference cell without faces is accepted
    template <std::size_t f, typename R = Reference>
    using face_type = BoundCell<Dim, typename R::template face_type<f>>;

private:
    /// Physical position x of one point [L].
    using SpatialArray = std::array<double, Dim>;
    /// Natural coordinates ξ ∈ Ω̂ of one point [-].
    using NaturalArray = std::array<double, tdim>;

    std::size_t id_{0};                                       ///< Identifier of the cell, its tag.
    std::array<const geom::Point<Dim>*, num_nodes> points_{}; ///< Bound positions, not owned.
    std::array<PetscInt, num_nodes> node_ids_{};              ///< Node ids, in local order.

public:
    /// Unbound cell with id 0 and every node id 0.
    constexpr BoundCell() = default;

    /// Unbound cell with identifier tag and the given node ids, in the order of the nodes of the
    /// reference cell.
    ///
    /// \param tag       identifier of the cell
    /// \param node_ids  range of exactly num_nodes PetscInt node ids (not checked)
    constexpr BoundCell(std::size_t tag, std::ranges::input_range auto&& node_ids)
        requires(std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>)
        : id_{tag}
    {
        std::ranges::copy(node_ids, node_ids_.begin());
    }

    /// Identifier of the cell given at construction.
    [[nodiscard]] constexpr std::size_t id() const noexcept { return id_; }

    /// Node id of local node a, the id of its vertex in the domain.
    ///
    /// \param a  local node index, a < num_nodes (assumed, not checked)
    [[nodiscard]] constexpr PetscInt node_id(std::size_t a) const noexcept { return node_ids_[a]; }

    /// Position x_a of local node a [L], the point bound by bind_point.
    ///
    /// \param a  local node index, a < num_nodes (assumed, not checked)
    /// \pre   node a is bound (not checked)
    [[nodiscard]] constexpr const geom::Point<Dim>& node_point(std::size_t a) const noexcept
    {
        // The precondition, stated to the optimizer (see Lagrange::shape).
        if (a >= num_nodes)
            std::unreachable();
        return *points_[a];
    }

    /// Reference node of local node a, which is a.
    [[nodiscard]] constexpr std::size_t reference_node(std::size_t a) const noexcept { return a; }

    /// Binds the position of local node a to point.
    ///
    /// \param a      local node index, a < num_nodes (assumed, not checked)
    /// \param point  non-owning pointer to the position of the node [L], non-null (not checked)
    constexpr void bind_point(std::size_t a, const geom::Point<Dim>* point) noexcept
    {
        points_[a] = point;
    }

    /// Value N_a(ξ) of the shape function of local node a [-].
    ///
    /// \param a   local node index, a < num_nodes (assumed, not checked)
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-]
    [[nodiscard]] constexpr double shape(std::size_t a, const NaturalArray& xi) const noexcept
    {
        if (a >= num_nodes)
            std::unreachable();
        return Reference::basis.shape_function(a, xi);
    }

    /// Derivative ∂N_a/∂ξ_j of the shape function of local node a along natural axis j [-].
    ///
    /// \param a   local node index, a < num_nodes (assumed, not checked)
    /// \param j   natural axis, j < tdim (assumed, not checked)
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-]
    [[nodiscard]] constexpr double
    shape_derivative(std::size_t a, std::size_t j, const NaturalArray& xi) const noexcept
    {
        if (a >= num_nodes)
            std::unreachable();
        return Reference::basis.shape_derivative(a, j, xi);
    }

    /// Physical position x(ξ) = Σ_a N_a(ξ) x_a of the natural point ξ [L].
    ///
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-]
    /// \pre   every node is bound (not checked)
    [[nodiscard]] constexpr SpatialArray position(const NaturalArray& xi) const noexcept
    {
        SpatialArray x{};
        for (std::size_t a = 0; a < num_nodes; ++a) {
            const double N = shape(a, xi);
            for (std::size_t i = 0; i < Dim; ++i)
                x[i] += N * points_[a]->coord(i);
        }
        return x;
    }

    /// Jacobian matrix J(ξ) = ∂x/∂ξ, J_ij = Σ_a x_{a,i} ∂N_a/∂ξ_j [L], Dim rows and tdim columns.
    ///
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-]
    /// \pre   every node is bound (not checked)
    [[nodiscard]] auto jacobian(const NaturalArray& xi) const noexcept
    {
        Eigen::Matrix<double, static_cast<int>(Dim), static_cast<int>(tdim)> J;
        J.setZero();
        for (std::size_t a = 0; a < num_nodes; ++a)
            for (std::size_t j = 0; j < tdim; ++j) {
                const double dN = shape_derivative(a, j, xi);
                for (std::size_t i = 0; i < Dim; ++i)
                    J(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) +=
                        points_[a]->coord(i) * dN;
            }
        return J;
    }
};

} // namespace fall_n::mesh
