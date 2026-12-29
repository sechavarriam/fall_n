// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Simplex mesh cell bound to nodes, mesh::Simplex<Dim, TopDim, Order>.
///
/// mesh::Simplex maps the reference simplex of geom::SimplexCell<TopDim, Order> into the
/// physical space through its nodes, x(ξ) = Σ_a N_a(ξ) x_a [Hughes2000_FEMlinearStaticDynamic]:
/// segments, triangles and tetrahedra of order 1 or 2. detail::is_simplex_cell and the concept
/// detail::SimplexFamily detect it.

#include <array>
#include <cstddef>
#include <memory>
#include <algorithm>
#include <span>
#include <ranges>
#include <type_traits>
#include <concepts>
#include <utility>

#include <petscsys.h>

#include <fall_n/math/Embeddable.hh>
#include <fall_n/geom/SimplexCell.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/geom/Vertex.hh>

#include <fall_n/gauss/SimplexRule.hh>

namespace fall_n::mesh {

/// Simplex cell of a Dim-dimensional physical space, bound to its nodes.
///
/// The reference cell is the unit simplex S = {ξ : ξ_k ≥ 0, ξ_1 + ⋯ + ξ_tdim ≤ 1} with its
/// vertices at the origin and at the tips of the tdim unit vectors. The cell maps it into the
/// physical affine space through the positions x_a of its nodes, the isoparametric map
/// [Hughes2000_FEMlinearStaticDynamic], [bathe2014_FiniteElementProcedures]
///
///     x(ξ) = Σ_a N_a(ξ) x_a,    J(ξ) = ∂x/∂ξ = Σ_a x_a ⊗ ∇_ξ N_a(ξ).
///
/// With the barycentric coordinates λ_0 = 1 − Σ_k ξ_k and λ_k = ξ_k, order 1 uses N_a = λ_a
/// at the tdim + 1 vertices. Order 2 uses λ_a (2 λ_a − 1) at the vertices and 4 λ_a λ_b at the
/// midpoint of edge (a, b). The cell has C(tdim + p, tdim) nodes for degree p: the vertices
/// first, then the edge midpoints in lexicographic order of their vertex pairs. Local node a
/// (0 ≤ a < num_nodes) is entry a of node_ids_ and of the bound pointers, and with the default
/// ordering_ it sits at reference node a of cell_type. Examples:
///
///     Simplex<3, 3, 1>  linear tetrahedron in 3D, 4 nodes
///     Simplex<3, 3, 2>  quadratic tetrahedron in 3D, 10 nodes
///     Simplex<3, 2, 1>  linear triangle in 3D, 3 nodes (face of a tetrahedron)
///     Simplex<3, 2, 2>  quadratic triangle in 3D, 6 nodes
///     Simplex<2, 2, 1>  linear triangle in 2D, 3 nodes
///     Simplex<2, 1, 1>  linear segment in 2D, 2 nodes (edge of a triangle)
///
/// bind_point binds a node to its position, a geom::Vertex of the domain or any other point. The
/// cell stores a non-owning pointer, so the point must outlive the cell and stay at the same
/// address. mesh::Cell erases the type of this class together with a quadrature rule, such as
/// gauss::SimplexRule.
///
/// \tparam Dim     dimension of the physical space, Dim ≥ TopDim (checked at compile time)
/// \tparam TopDim  topological dimension of the simplex; models math::Embeddable (1..3)
/// \tparam Order   polynomial degree of the basis, 1 or 2. This template does not check it.
///                 geom::SimplexBasis defines no other degree, so other values do not compile
///                 once shape() or shape_derivative() is used.
template <std::size_t Dim, std::size_t TopDim, std::size_t Order>
    requires(fall_n::math::Embeddable<TopDim> && TopDim <= Dim)
class Simplex {
    /// Physical position x of one point, Dim coordinates [L].
    using SpatialArray = std::array<double, Dim>;
    /// Natural coordinates ξ ∈ S of one point, TopDim entries [-].
    using NaturalArray = std::array<double, TopDim>;

public:
    /// Reference simplex with its nodes, basis and face table. All its members are static, so
    /// the cell stores no object of this type.
    using cell_type = geom::SimplexCell<TopDim, Order>;
    /// Quadrature rule of the cell when the program names none.
    using rule_type = typename cell_type::rule_type;

    /// Cell of a face, of the same family and order. Every face has the same type, and the end
    /// points of a line have none.
    ///
    /// \tparam f  face index, f < cell_type::num_faces
    template <std::size_t f>
        requires(TopDim > 1 && f < cell_type::num_faces)
    using face_type = Simplex<Dim, (TopDim > 1 ? TopDim - 1 : 1), Order>;

    /// Dimension of the physical space in which the cell lies, Dim.
    static inline constexpr std::size_t dim = Dim;
    /// Topological dimension of the simplex: 1 segment, 2 triangle, 3 tetrahedron.
    static inline constexpr std::size_t tdim = TopDim;
    /// Polynomial degree p of the basis, Order.
    static inline constexpr std::size_t degree = Order;
    /// Number of nodes, C(tdim + p, tdim): tdim + 1 for p = 1, (tdim + 1)(tdim + 2)/2 for p = 2.
    static inline constexpr std::size_t num_nodes = geom::detail::num_simplex_nodes(TopDim, Order);

    /// Non-owning pointers to the bound node positions, one per local node.
    using points_type = std::array<const geom::Point<dim>*, num_nodes>;
    /// Non-owning pointers to the coordinate arrays of the bound node positions, one per node.
    using coords_type = std::array<const double*, num_nodes>;
    /// Non-owning pointers to vertices, one per local node, for the constructor that binds the
    /// cell to them.
    using vertices_type = std::array<const geom::Vertex<dim>*, num_nodes>;

private:
    /// Identifier of the cell, the tag given at construction, 0 by
    /// default. It is not the DMPlex point of the cell (mesh::Cell::plex_id).
    std::size_t id_{0};
    /// Position of each local node, set by bind_point and null until then. The
    /// cell does not own the points.
    points_type points_{};
    /// Coordinates of each bound position, coords_[a] = points_[a]->data(), so coords_[a][k]
    /// is x_{a,k} [L]. position(), coords() and jacobian() read the node coordinates through it.
    coords_type coords_{};
    /// Node id of each local node, in local order. A node id is the identifier the domain
    /// gives the node (the tag the node was created with), under which the domain binds the node to
    /// the cell. It is neither a DMPlex point nor a degree-of-freedom index.
    std::array<PetscInt, num_nodes> node_ids_{};

    /// Reference node of each local node: local node a uses the basis function and the
    /// reference node ordering_[a] of cell_type. It is the identity 0, 1, …, num_nodes − 1
    /// unless the ordering constructor sets it, and it must be a permutation (not checked).
    /// shape(), shape_derivative() and jacobian() apply it.
    /// Known limitation: position() and coords() ignore it, so a non-identity ordering makes
    /// position() disagree with shape() and jacobian().
    std::array<PetscInt, num_nodes> ordering_{[]<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{static_cast<PetscInt>(I)...};
    }(std::make_index_sequence<num_nodes>{})};

public:
    /// Reference node of local node a: the index in cell_type of the node and of the shape
    /// function that it takes. It is a unless the cell was built with a node ordering.
    ///
    /// \param a  local node index, a < num_nodes (assumed, not checked)
    constexpr std::size_t reference_node(std::size_t a) const noexcept
    {
        return static_cast<std::size_t>(ordering_[a]);
    }

    /// Identifier of the cell given at construction, id_.
    auto id() const noexcept { return id_; }
    /// Sets the identifier of the cell.
    ///
    /// \param id  identifier stored in id_
    void set_id(std::size_t id) noexcept { id_ = id; }

    /// Node id of local node i, entry i of node_ids_.
    ///
    /// \param i  local node index, i < num_nodes (assumed, not checked)
    PetscInt node_id(std::size_t i) const noexcept { return node_ids_[i]; }
    /// Node ids of all local nodes, in local order.
    ///
    /// \return a view into this cell, valid while the cell lives at the same address
    std::span<const PetscInt> node_ids() const noexcept
    {
        return std::span<const PetscInt>(node_ids_);
    }
    /// Position x_i of local node i, the point bound by bind_point.
    ///
    /// \param i  local node index, i < num_nodes (assumed, not checked)
    /// \pre   node i is bound (not checked; an unbound node dereferences a null pointer)
    /// \return a reference to the bound point [L], which the cell does not own
    const geom::Point<dim>& node_point(std::size_t i) const noexcept { return *points_[i]; }

    /// Binds the position of local node i to point, for the geometry only.
    ///
    /// \param i      local node index, i < num_nodes (assumed, not checked)
    /// \param point  non-owning pointer to the position of node i [L]. It must be non-null
    ///               (not checked), outlive the cell and stay at the same address.
    /// \post  node_point(i) is *point and coords_[i] is point->data()
    void bind_point(std::size_t i, const geom::Point<dim>* point) noexcept
    {
        points_[i] = point;
        coords_[i] = point->data();
    }

    // Shape functions.

    /// Value N_i(ξ) of the shape function of local node i at the natural point ξ.
    ///
    /// It evaluates basis function ordering_[i] of cell_type. The functions satisfy
    /// Σ_i N_i(ξ) = 1 and take the value δ_ib at the reference node of local node b.
    ///
    /// \param i   local node index, i < num_nodes (assumed, not checked)
    /// \param xi  natural coordinates ξ ∈ S [-]
    /// \return N_i(ξ) [-]
    constexpr inline double shape(std::size_t i, const NaturalArray& xi) const noexcept
    {
        return cell_type::basis.shape_function(ordering_[i], xi);
    }

    /// Derivative ∂N_i/∂ξ_j of the shape function of local node i along natural axis j.
    ///
    /// The derivative is taken with respect to the natural coordinate ξ_j, not the physical
    /// coordinate. For tdim = dim the physical gradient is ∇ₓN_i = J⁻ᵀ ∇_ξ N_i.
    ///
    /// \param i   local node index, i < num_nodes (assumed, not checked)
    /// \param j   natural axis, j < tdim (assumed, not checked)
    /// \param xi  natural coordinates ξ ∈ S [-]
    /// \return ∂N_i/∂ξ_j [-]
    constexpr inline double
    shape_derivative(std::size_t i, std::size_t j, const NaturalArray& xi) const noexcept
    {
        return cell_type::basis.shape_derivative(ordering_[i], j, xi);
    }

    // Coordinates and isoparametric map.

    /// Node coordinates grouped by physical axis, coords()[k][a] = x_{a,k}.
    ///
    /// The nodes are in local order and ordering_ is not applied.
    ///
    /// \pre   every node is bound (not checked)
    /// \return dim arrays of num_nodes coordinates [L], by value
    constexpr inline auto coords() const noexcept
    {
        using CoordArray = std::array<std::array<double, num_nodes>, dim>;
        CoordArray coords{};
        for (std::size_t i = 0; i < dim; ++i) {
            for (std::size_t j = 0; j < num_nodes; ++j) {
                coords[i][j] = coords_[j][i];
            }
        }
        return coords;
    }

    /// Physical position x(ξ) = Σ_a N_a(ξ) x_a of the natural point ξ on the reference simplex.
    ///
    /// Each coordinate is interpolated with cell_type::basis from coords(), node a paired with
    /// reference basis function a. Known limitation: ordering_ is not applied (see there).
    ///
    /// \param xi  natural coordinates ξ ∈ S [-], tdim entries
    /// \pre   every node is bound (not checked)
    /// \return the position x(ξ) [L], dim coordinates
    constexpr inline SpatialArray position(const NaturalArray& xi) const noexcept
    {
        SpatialArray X{};
        auto F = coords();
        for (std::size_t i = 0; i < dim; ++i) {
            X[i] = cell_type::basis.interpolate(F[i], xi);
        }
        return X;
    }

    /// Jacobian matrix J(ξ) = ∂x/∂ξ of the isoparametric map, J_ij = Σ_a x_{a,i} ∂N_a/∂ξ_j.
    ///
    /// J has dim rows and tdim columns. Column j is the tangent vector ∂x/∂ξ_j. For order 1
    /// it does not depend on ξ.
    ///
    /// \param xi  natural coordinates ξ ∈ S [-]
    /// \pre   every node is bound (not checked)
    /// \return Eigen::Matrix<double, dim, tdim> [L]
    constexpr inline auto jacobian(const NaturalArray& xi) const noexcept
    {
        Eigen::Matrix<double, dim, tdim> J = Eigen::Matrix<double, dim, tdim>::Zero();

        for (std::size_t k = 0; k < num_nodes; ++k) {
            const auto* x = coords_[k];
            for (std::size_t i = 0; i < dim; ++i) {
                for (std::size_t j = 0; j < tdim; ++j) {
                    J(i, j) += x[i] * shape_derivative(k, j, xi);
                }
            }
        }
        return J;
    }

    /// Signed Jacobian determinant det J(ξ) of a full-dimensional cell (tdim = dim).
    ///
    /// It is negative when the node order inverts the orientation of the reference simplex.
    /// mesh::Cell::measure_density uses |det J|. The measure of a linear simplex is
    /// |det J| / tdim!.
    ///
    /// \param xi  natural coordinates ξ ∈ S [-]
    /// \return det J(ξ) [L^dim]. Only declared when tdim == dim (checked at compile time).
    constexpr inline auto detJ(const NaturalArray& xi) const noexcept
        requires(tdim == dim)
    {
        return jacobian(xi).determinant();
    }

    // Constructors.

    /// Unbound cell with id 0, every node id 0 and the identity ordering.
    constexpr Simplex() = default;

    /// Cell bound to the given vertices, local node a to vertices[a].
    ///
    /// node_id(a) is the id of vertices[a]. The id of the cell stays 0.
    ///
    /// \param vertices  non-owning pointers to num_nodes vertices. Each must be non-null (not
    ///                  checked), outlive the cell and stay at the same address.
    constexpr explicit Simplex(const vertices_type& vertices)
    {
        for (std::size_t i = 0; i < num_nodes; ++i) {
            node_ids_[i] = static_cast<PetscInt>(vertices[i]->id());
            bind_point(i, vertices[i]);
        }
    }

    /// Unbound cell with identifier tag and the given node ids, in local order.
    ///
    /// \param tag       identifier of the cell, stored in id_
    /// \param node_ids  input range of PetscInt node ids. It must hold exactly num_nodes ids
    ///                  (not checked): a longer range writes past node_ids_ and a shorter one
    ///                  leaves the last ids at 0.
    constexpr Simplex(std::size_t tag, std::ranges::input_range auto&& node_ids)
        requires(std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>)
        : id_{tag}
    {
        std::ranges::copy(node_ids, node_ids_.begin());
    }

    /// Unbound cell with identifier tag, the given node ids and the given ordering.
    ///
    /// \param tag             identifier of the cell, stored in id_
    /// \param node_ids        input range of exactly num_nodes PetscInt node ids (not checked)
    /// \param local_ordering  input range of exactly num_nodes reference node indices, stored
    ///                        in ordering_. It must be a permutation of 0, …, num_nodes − 1
    ///                        (not checked). Known limitation: position() ignores it (see
    ///                        ordering_).
    constexpr Simplex(std::size_t tag,
                      std::ranges::input_range auto&& node_ids,
                      std::ranges::input_range auto&& local_ordering)
        requires(std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>)
        : id_{tag}
    {
        std::ranges::copy(node_ids, node_ids_.begin());
        std::ranges::copy(local_ordering, ordering_.begin());
    }

    /// Copies the identifier, node ids, ordering and pointers. The copy refers to the same
    /// bound points and nodes.
    constexpr Simplex(const Simplex&) = default;
    /// Moves the cell. The pointers are copied, so both cells refer to the same bound nodes.
    constexpr Simplex(Simplex&&) = default;
    /// Copy assignment, with the same sharing of bound nodes as the copy constructor.
    constexpr Simplex& operator=(const Simplex&) = default;
    /// Move assignment, with the same sharing of bound nodes as the move constructor.
    constexpr Simplex& operator=(Simplex&&) = default;
    /// Destroys the cell. The bound points and nodes are not destroyed.
    constexpr ~Simplex() = default;
};

} // namespace fall_n::mesh

namespace fall_n::mesh::detail {

/// True when T is a simplex mesh cell, a specialization of mesh::Simplex; false otherwise.
///
/// \tparam T  type to test, without cv or reference qualifiers
template <typename T>
inline constexpr bool is_simplex_cell = false;

/// Specialization that marks every mesh::Simplex<Dim, TopDim, Order> as a simplex cell.
template <std::size_t Dim, std::size_t TopDim, std::size_t Order>
inline constexpr bool is_simplex_cell<Simplex<Dim, TopDim, Order>> = true;

/// Satisfied by the specializations of mesh::Simplex, with any cv or reference qualifiers.
///
/// detail::Holder uses it to take the face tables of geom::SimplexCell and to build simplex
/// face cells.
///
/// \tparam T  type to test
template <typename T>
concept SimplexFamily = is_simplex_cell<std::remove_cvref_t<T>>;

} // namespace fall_n::mesh::detail
