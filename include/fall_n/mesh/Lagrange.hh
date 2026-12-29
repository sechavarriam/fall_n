// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Tensor-product Lagrange mesh cell bound to nodes, mesh::Lagrange<Dim, N...>.
///
/// mesh::Lagrange maps the reference cell geom::LagrangeCell<N...> on [−1, 1]^tdim into the
/// physical space through the positions of its nodes, x(ξ) = Σ_a N_a(ξ) x_a
/// [Hughes2000_FEMlinearStaticDynamic]. The variable template detail::is_lagrange_cell and
/// the concept detail::LagrangeFamily detect it.

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <memory>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <fall_n/Node.hh>

#include <fall_n/math/Embeddable.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/Point.hh>

#include <fall_n/gauss/Legendre.hh>

namespace fall_n::mesh {

/// Tensor-product Lagrange cell of a Dim-dimensional physical space, bound to its nodes.
///
/// The cell maps the reference cell Ω̂ = [−1, 1]^tdim of geom::LagrangeCell<N...> into the
/// physical affine space through the positions x_a of its nodes, the isoparametric map
/// [Hughes2000_FEMlinearStaticDynamic], [bathe2014_FiniteElementProcedures]
///
///     x(ξ) = Σ_a N_a(ξ) x_a,    J(ξ) = ∂x/∂ξ = Σ_a x_a ⊗ ∇_ξ N_a(ξ).
///
/// N_a is the product, axis by axis, of one-dimensional Lagrange polynomials on N_k equally
/// spaced nodes in [−1, 1] (geom::detail::equispaced_nodes). Local node a (0 ≤ a < num_nodes)
/// is entry a of node_ids_ and of the bound pointers. With the default ordering_ it sits at
/// reference node a of cell_type, whose flat index runs fastest along the first axis
/// (fall_n::util::unflatten).
///
/// The cell has two bindings. bind_point stores the position of a node (geometry only), and
/// bind_node also stores the analysis node that carries its degrees of freedom. Both store
/// non-owning pointers, so the bound objects must outlive the cell and must stay at the same
/// address. mesh::Cell erases the type of this class together with a quadrature rule.
///
/// \tparam Dim  dimension of the physical space; models math::Embeddable (1..3)
/// \tparam N    number of nodes along each reference axis, one value per axis. The number of
///              values is the topological dimension tdim, with 1 ≤ tdim ≤ Dim (checked at
///              compile time). Each N_k ≥ 2 is assumed, not checked: N_k = 1 places a single
///              node at −1 and gives a zero column of J.
template <std::size_t Dim, std::size_t... N>
    requires(fall_n::math::Embeddable<Dim> && sizeof...(N) > 0 && sizeof...(N) <= Dim)
class Lagrange {
    /// Physical position x of one point, Dim coordinates [L]. In one dimension it is still a
    /// one-entry array.
    using SpatialArray = std::array<double, Dim>;
    /// Natural coordinates ξ ∈ Ω̂ of one point, tdim entries [-].
    using NaturalArray = std::array<double, sizeof...(N)>;

    /// Point of the reference cell, a geom::Point with tdim coordinates. No member uses it.
    using Point = geom::Point<sizeof...(N)>;

public:
    /// Reference cell Ω̂ = [−1, 1]^tdim with its nodes, basis and face topology. All its
    /// members are static, so the cell stores no object of this type.
    using cell_type = geom::LagrangeCell<N...>;

    /// Dimension of the physical space in which the cell lies, Dim.
    static inline constexpr std::size_t dim = Dim;
    /// Topological dimension of the cell, the number of reference axes: 1 line, 2 surface,
    /// 3 volume.
    static inline constexpr std::size_t tdim = sizeof...(N);

    /// Number of nodes, the product N_0 N_1 ⋯ of the node counts per axis.
    static inline constexpr std::size_t num_nodes = (... * N);

    /// Non-owning pointers to the bound node positions, one per local node.
    using points_type = std::array<const geom::Point<dim>*, num_nodes>;
    /// Non-owning pointers to the coordinate arrays of the bound node positions, one per node.
    using coords_type = std::array<const double*, num_nodes>;
    /// Non-owning pointers to the bound analysis nodes, one per local node. The binding
    /// constructor takes an array of this type.
    using nodes_type = std::array<Node<dim>*, num_nodes>;

private:
    /// Identifier of the cell, the tag given at construction, 0 by
    /// default. It is not the DMPlex point of the cell (mesh::Cell::plex_id).
    std::size_t id_{0};
    /// Position of each local node, set by bind_point or bind_node and null until then. The
    /// cell does not own the points.
    points_type points_{};
    /// Coordinates of each bound position, coords_[a] = points_[a]->data(), so coords_[a][k] is
    /// x_{a,k} [L]. position(), coords() and jacobian() read the node coordinates through it.
    coords_type coords_{};
    /// Analysis node of each local node, set by bind_node and null until then. The analysis
    /// layer reads degrees of freedom, constraints and the PETSc layout through it. The cell
    /// does not own the nodes.
    nodes_type node_ptrs_{};
    /// True once bind_node has bound at least one node, not necessarily all of them. No member
    /// of the class reads it.
    bool has_nodes_{false};

    /// Node id of each local node, in local order. A node id is the identifier the domain gives
    /// the node (the tag the node was created with), under which the domain binds the node to the
    /// cell. It is neither a DMPlex point nor a degree-of-freedom index.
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
    /// Identifier of the cell given at construction, id_.
    auto id() const noexcept { return id_; };
    /// Sets the identifier of the cell.
    ///
    /// \param id  identifier stored in id_
    void set_id(std::size_t id) noexcept { id_ = id; };

    /// Node id of local node i (see node_ids_): an id, not the Node, which node(i) returns.
    ///
    /// \param i  local node index, i < num_nodes (assumed, not checked)
    PetscInt node_id(std::size_t i) const noexcept { return node_ids_[i]; };
    /// Node ids of all local nodes, in local order.
    ///
    /// \return a view into this cell, valid while the cell lives at the same address
    std::span<const PetscInt> node_ids() const noexcept
    {
        return std::span<const PetscInt>(node_ids_);
    };
    /// Position x_i of local node i, the point bound by bind_point or bind_node.
    ///
    /// \param i  local node index, i < num_nodes (assumed, not checked)
    /// \pre   node i is bound (not checked; an unbound node dereferences a null pointer)
    /// \return a reference to the bound point [L], which the cell does not own
    const geom::Point<dim>& node_point(std::size_t i) const noexcept
    {
        // The precondition, stated to the optimizer (see shape()).
        if (i >= num_nodes)
            std::unreachable();
        return *points_[i];
    };
    /// Analysis Node bound to local node i by bind_node, the node whose id is node_id(i).
    ///
    /// The member is const and returns a mutable reference because the cell only refers to the
    /// node and does not own it.
    ///
    /// \param i  local node index, i < num_nodes (assumed, not checked)
    /// \pre   bind_node(i, …) was called (not checked; otherwise a null pointer is dereferenced)
    Node<dim>& node(std::size_t i) const noexcept { return *node_ptrs_[i]; };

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
    };

    /// Binds local node i to an analysis node, both as its position and as its node.
    ///
    /// Node<dim> derives from geom::Point<dim>, so the node is also the position of node i.
    ///
    /// \param i     local node index, i < num_nodes (assumed, not checked)
    /// \param node  non-owning pointer to the node. It must be non-null (not checked), outlive
    ///              the cell and stay at the same address.
    /// \post  node_point(i) and node(i) both refer to *node, and has_nodes_ is true
    void bind_node(std::size_t i, Node<dim>* node) noexcept
    {
        bind_point(i, node);
        node_ptrs_[i] = node;
        has_nodes_ = true;
    };

    /// Value N_i(ξ) of the shape function of local node i at the natural point ξ.
    ///
    /// It evaluates basis function ordering_[i] of cell_type. The functions satisfy
    /// Σ_i N_i(ξ) = 1 and take the value δ_ib at the reference node of local node b.
    ///
    /// \param i   local node index, i < num_nodes (assumed, not checked)
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-]
    /// \return N_i(ξ) [-]
    constexpr inline double shape(std::size_t i, const NaturalArray& xi) const noexcept
    {
        // The precondition, stated to the optimizer. An element that holds a mesh::Cell loops
        // to its own number of nodes, which the compiler cannot relate to num_nodes where it
        // inlines this type behind the virtual call. GCC 16 reports -Warray-bounds here when it
        // is not stated.
        if (i >= num_nodes)
            std::unreachable();
        return cell_type::basis.shape_function(ordering_[i], xi);
    };

    /// Derivative ∂N_i/∂ξ_j of the shape function of local node i along natural axis j.
    ///
    /// The derivative is taken with respect to the natural coordinate ξ_j, not the physical
    /// coordinate. For tdim = dim the physical gradient is ∇ₓN_i = J⁻ᵀ ∇_ξ N_i.
    ///
    /// \param i   local node index, i < num_nodes (assumed, not checked)
    /// \param j   natural axis, j < tdim (assumed, not checked)
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-]
    /// \return ∂N_i/∂ξ_j [-]
    constexpr inline double
    shape_derivative(std::size_t i, std::size_t j, const NaturalArray& xi) const noexcept
    {
        return cell_type::basis.shape_derivative(ordering_[i], j, xi);
    };

    /// Node coordinates grouped by physical axis, coords()[k][a] = x_{a,k}.
    ///
    /// The nodes are in local order and ordering_ is not applied.
    ///
    /// \pre   every node is bound (not checked)
    /// \return dim arrays of num_nodes coordinates [L], by value
    constexpr inline auto coords() const noexcept
    {
        using CoordArray = std::array<std::array<double, num_nodes>, dim>;
        std::size_t i, j;

        CoordArray coords{};
        for (i = 0; i < dim; ++i) {
            for (j = 0; j < num_nodes; ++j) {
                coords[i][j] = coords_[j][i];
            }
        }
        return coords;
    };

    /// Physical position x(ξ) = Σ_a N_a(ξ) x_a of the natural point ξ.
    ///
    /// Each coordinate is interpolated with cell_type::basis from coords(), node a paired with
    /// reference basis function a. Known limitation: ordering_ is not applied (see there).
    ///
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-], tdim entries
    /// \pre   every node is bound (not checked)
    /// \return the position x(ξ) [L], dim coordinates
    constexpr inline SpatialArray position(const NaturalArray& xi) const noexcept
    {

        std::size_t i;
        SpatialArray X{0};
        auto F = coords();

        for (i = 0; i < dim; ++i)
            X[i] = cell_type::basis.interpolate(F[i], xi);
        return X;
    };

    /// Jacobian matrix J(ξ) = ∂x/∂ξ of the isoparametric map, J_ij = Σ_a x_{a,i} ∂N_a/∂ξ_j.
    ///
    /// J has dim rows and tdim columns. Column j is the tangent vector ∂x/∂ξ_j.
    ///
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-]
    /// \pre   every node is bound (not checked)
    /// \return Eigen::Matrix<double, dim, tdim> [L]
    constexpr inline auto jacobian(const NaturalArray& xi) const noexcept
    {
        Eigen::Matrix<double, dim, tdim> J = Eigen::Matrix<double, dim, tdim>::Zero();

        for (std::size_t k = 0; k < num_nodes; ++k) {
            const auto* x = coords_[k];
            for (std::size_t i = 0; i < dim; ++i) {
                for (std::size_t j = 0; j < tdim; ++j) {
                    J(i, j) += (x[i] * shape_derivative(k, j, xi));
                }
            }
        }
        return J;
    };

    /// Signed Jacobian determinant det J(ξ) of a full-dimensional cell (tdim = dim).
    ///
    /// It is negative when the node order inverts the orientation of the reference cell.
    /// mesh::Cell::measure_density uses |det J|.
    ///
    /// \param xi  natural coordinates ξ ∈ Ω̂ [-]
    /// \return det J(ξ) [L^dim]. Only declared when tdim == dim (checked at compile time).
    constexpr inline auto detJ(const NaturalArray& xi) const noexcept
        requires(tdim == dim)
    {
        return jacobian(xi).determinant();
    };

    // Constructor
    /// Unbound cell with id 0, every node id 0 and the identity ordering.
    constexpr Lagrange() = default;

    /// Cell bound to the given analysis nodes, local node a to nodes[a].
    ///
    /// It binds every node, coordinates for the geometry and pointers for the analysis layer,
    /// and node_id(a) is the id of nodes[a]. The id of the cell stays 0.
    ///
    /// \param nodes  non-owning pointers to num_nodes nodes. Each must be non-null (not checked),
    ///               outlive the cell and stay at the same address.
    constexpr explicit Lagrange(const nodes_type& nodes)
    {
        for (std::size_t i = 0; i < num_nodes; ++i) {
            node_ids_[i] = static_cast<PetscInt>(nodes[i]->id());
            bind_node(i, nodes[i]);
        }
    };

    /// Unbound cell with identifier tag and the given node ids, in local order.
    ///
    /// \param tag       identifier of the cell, stored in id_
    /// \param node_ids  input range of PetscInt node ids. It must hold exactly num_nodes ids
    ///                  (not checked): a longer range writes past node_ids_ and a shorter one
    ///                  leaves the last ids at 0.
    constexpr Lagrange(std::size_t tag, std::ranges::input_range auto&& node_ids)
        requires(std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>)
        : id_{tag}
    {
        std::ranges::copy(node_ids, node_ids_.begin());
    };

    /// Unbound cell with identifier tag, the given node ids and the given ordering.
    ///
    /// \param tag             identifier of the cell, stored in id_
    /// \param node_ids        input range of exactly num_nodes PetscInt node ids (not checked)
    /// \param local_ordering  input range of exactly num_nodes reference node indices, stored in
    ///                        ordering_. It must be a permutation of 0, …, num_nodes − 1 (not
    ///                        checked). Known limitation: position() ignores it (see ordering_).
    constexpr Lagrange(std::size_t tag,
                       std::ranges::input_range auto&& node_ids,
                       std::ranges::input_range auto&& local_ordering)
        requires(std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>)
        : id_{tag}
    {
        std::ranges::copy(node_ids, node_ids_.begin());
        std::ranges::copy(local_ordering, ordering_.begin());
    };

    /// Copies the identifier, node ids, ordering and pointers. The copy refers to the same
    /// bound points and nodes.
    constexpr Lagrange(const Lagrange& other) = default;

    /// Moves the cell. The pointers are copied, so both cells refer to the same bound nodes.
    constexpr Lagrange(Lagrange&& other) = default;

    /// Copy assignment, with the same sharing of bound nodes as the copy constructor.
    constexpr Lagrange& operator=(const Lagrange& other) = default;

    /// Move assignment, with the same sharing of bound nodes as the move constructor.
    constexpr Lagrange& operator=(Lagrange&& other) = default;
    /// Destroys the cell. The bound points and nodes are not destroyed.
    constexpr ~Lagrange() = default;

}; // class Lagrange

} // namespace fall_n::mesh

namespace fall_n::mesh::detail {

/// True when T is a Lagrange mesh cell, a specialization of mesh::Lagrange; false otherwise.
///
/// \tparam T  type to test, without cv or reference qualifiers
template <typename T>
inline constexpr bool is_lagrange_cell = false;

/// Specialization that marks every mesh::Lagrange<Dim, N...> as a Lagrange cell.
template <std::size_t Dim, std::size_t... N>
inline constexpr bool is_lagrange_cell<Lagrange<Dim, N...>> = true;

/// Satisfied by the specializations of mesh::Lagrange, with any cv or reference qualifiers.
///
/// \tparam T  type to test
template <typename T>
concept LagrangeFamily = is_lagrange_cell<std::remove_cvref_t<T>>;

} // namespace fall_n::mesh::detail
