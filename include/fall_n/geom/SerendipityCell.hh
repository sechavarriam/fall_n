// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Serendipity reference cells on [−1, 1]^d of degree 1 and 2: the node table, the basis
/// geom::SerendipityBasis and the cell geom::SerendipityCell with its faces. Degree 2 keeps the
/// corner and mid-edge nodes of the quadratic Lagrange cell and drops its face and interior
/// nodes, so Quad8 has 8 nodes and Hex20 has 20 [Arnold2011_Serendipity]. The shape functions
/// follow the corner and mid-edge construction of [bathe2014_FiniteElementProcedures].

#include <array>
#include <cstddef>
#include <utility>

#include <fall_n/gauss/Legendre.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/math/Embeddable.hh>

namespace fall_n::geom::detail {

/// Number of nodes of the serendipity cell of topological dimension d and degree p.
///
/// n(d, 1) = 2^d, the corners, and n(d, 2) = 2^d + d·2^{d−1}, the corners and the edge
/// midpoints. That is 2, 4, 8 nodes for p = 1 and 3, 8, 20 for p = 2 in d = 1, 2, 3
/// [Arnold2011_Serendipity].
///
/// \param top_dim  topological dimension d of the cell [-]
/// \param order    polynomial degree p [-]
/// \return the node count, or 0 when p is neither 1 nor 2
/// \pre top_dim ≥ 1 (assumed, not checked). For top_dim = 0 and p = 2 the shift count wraps.
consteval std::size_t num_serendipity_nodes(std::size_t top_dim, std::size_t order)
{
    if (order == 1) {
        return std::size_t{1} << top_dim;
    }
    if (order == 2) {
        return (std::size_t{1} << top_dim) + top_dim * (std::size_t{1} << (top_dim - 1));
    }
    return 0;
}

/// Natural coordinates ξ̂_i of the nodes of the serendipity cell of dimension d and degree p.
///
/// Every coordinate is −1, 0 or +1. With (ξ, η, ζ) = (ξ_0, ξ_1, ξ_2) the order is
/// - d = 1: ξ = −1, +1 for p = 1 and ξ = −1, 0, +1 for p = 2, so the midpoint is node 1;
/// - d = 2: the corners counterclockwise from (−1, −1), then for p = 2 the midpoints of the
///   edges 0–1, 1–2, 2–3 and 3–0;
/// - d = 3: the corners of the face ζ = −1 counterclockwise seen from ζ > 0, the corners of
///   ζ = +1 in the same order, then for p = 2 the midpoints of the edges of ζ = −1 (nodes 8 to
///   11), of ζ = +1 (12 to 15) and of the four edges parallel to ζ (16 to 19).
/// mesh::Serendipity binds mesh nodes in another order through its ordering permutation.
///
/// \tparam TopDim  topological dimension d, 1 ≤ d ≤ 3 (models math::Embeddable)
/// \tparam Order   polynomial degree p, 1 or 2 (checked by the requires clause)
/// \return the num_serendipity_nodes(d, p) nodes as points of [−1, 1]^d
template <std::size_t TopDim, std::size_t Order>
    requires(fall_n::math::Embeddable<TopDim> && (Order == 1 || Order == 2))
consteval auto serendipity_nodes()
{
    constexpr std::size_t num_nodes = num_serendipity_nodes(TopDim, Order);
    std::array<Point<TopDim>, num_nodes> nodes{};

    if constexpr (TopDim == 1) {
        nodes[0] = Point<1>(std::array<double, 1>{-1.0});
        if constexpr (Order == 1) {
            nodes[1] = Point<1>(std::array<double, 1>{1.0});
        } else {
            nodes[1] = Point<1>(std::array<double, 1>{0.0});
            nodes[2] = Point<1>(std::array<double, 1>{1.0});
        }
    } else if constexpr (TopDim == 2) {
        // clang-format off: one column per reference coordinate
        nodes[0] = Point<2>(std::array<double, 2>{-1.0, -1.0});
        nodes[1] = Point<2>(std::array<double, 2>{ 1.0, -1.0});
        nodes[2] = Point<2>(std::array<double, 2>{ 1.0,  1.0});
        nodes[3] = Point<2>(std::array<double, 2>{-1.0,  1.0});
        if constexpr (Order == 2) {
            nodes[4] = Point<2>(std::array<double, 2>{ 0.0, -1.0});
            nodes[5] = Point<2>(std::array<double, 2>{ 1.0,  0.0});
            nodes[6] = Point<2>(std::array<double, 2>{ 0.0,  1.0});
            nodes[7] = Point<2>(std::array<double, 2>{-1.0,  0.0});
        }
    } else if constexpr (TopDim == 3) {
        nodes[0] = Point<3>(std::array<double, 3>{-1.0, -1.0, -1.0});
        nodes[1] = Point<3>(std::array<double, 3>{ 1.0, -1.0, -1.0});
        nodes[2] = Point<3>(std::array<double, 3>{ 1.0,  1.0, -1.0});
        nodes[3] = Point<3>(std::array<double, 3>{-1.0,  1.0, -1.0});
        nodes[4] = Point<3>(std::array<double, 3>{-1.0, -1.0,  1.0});
        nodes[5] = Point<3>(std::array<double, 3>{ 1.0, -1.0,  1.0});
        nodes[6] = Point<3>(std::array<double, 3>{ 1.0,  1.0,  1.0});
        nodes[7] = Point<3>(std::array<double, 3>{-1.0,  1.0,  1.0});
        if constexpr (Order == 2) {
            nodes[ 8] = Point<3>(std::array<double, 3>{ 0.0, -1.0, -1.0});
            nodes[ 9] = Point<3>(std::array<double, 3>{ 1.0,  0.0, -1.0});
            nodes[10] = Point<3>(std::array<double, 3>{ 0.0,  1.0, -1.0});
            nodes[11] = Point<3>(std::array<double, 3>{-1.0,  0.0, -1.0});
            nodes[12] = Point<3>(std::array<double, 3>{ 0.0, -1.0,  1.0});
            nodes[13] = Point<3>(std::array<double, 3>{ 1.0,  0.0,  1.0});
            nodes[14] = Point<3>(std::array<double, 3>{ 0.0,  1.0,  1.0});
            nodes[15] = Point<3>(std::array<double, 3>{-1.0,  0.0,  1.0});
            nodes[16] = Point<3>(std::array<double, 3>{-1.0, -1.0,  0.0});
            nodes[17] = Point<3>(std::array<double, 3>{ 1.0, -1.0,  0.0});
            nodes[18] = Point<3>(std::array<double, 3>{ 1.0,  1.0,  0.0});
            nodes[19] = Point<3>(std::array<double, 3>{-1.0,  1.0,  0.0});
        }
        // clang-format on
    }

    return nodes;
}

} // namespace fall_n::geom::detail

namespace fall_n::geom {

/// Serendipity shape functions N_i(ξ) of degree 1 or 2 on the reference cell Ω̂ = [−1, 1]^d.
///
/// With ξ̂_i ∈ {−1, 0, 1}^d the natural coordinates of node i, the shape functions are
/// [bathe2014_FiniteElementProcedures]
/// - degree 1: N_i(ξ) = 2^{−d} ∏_k (1 + ξ̂_ik ξ_k), the multilinear Lagrange functions;
/// - degree 2, corner node: N_i(ξ) = 2^{−d} ∏_k (1 + ξ̂_ik ξ_k) · (Σ_k ξ̂_ik ξ_k − d + 1);
/// - degree 2, midpoint of an edge parallel to axis a (ξ̂_ia = 0):
///   N_i(ξ) = 2^{−(d−1)} (1 − ξ_a²) ∏_{k≠a} (1 + ξ̂_ik ξ_k).
/// The corner function equals the multilinear function minus half the mid-edge functions of
/// the d edges that meet at the corner. The functions satisfy N_i(ξ̂_j) = δ_ij and Σ_i N_i = 1.
/// All members are static or constexpr; the object holds no state. shape_function and
/// shape_derivative take ξ and return the value, as in LagrangeBasis and SimplexBasis.
///
/// \tparam TopDim  topological dimension d, 1 ≤ d ≤ 3 (models math::Embeddable)
/// \tparam Order   polynomial degree p, 1 or 2 (checked by the requires clause)
template <std::size_t TopDim, std::size_t Order>
    requires(fall_n::math::Embeddable<TopDim> && (Order == 1 || Order == 2))
class SerendipityBasis {
public:
    /// Topological dimension d of the reference cell, equal to TopDim.
    static constexpr std::size_t dim = TopDim;
    /// Polynomial degree p, equal to Order.
    static constexpr std::size_t degree = Order;
    /// Number of nodes and of shape functions, num_serendipity_nodes(d, p).
    static constexpr std::size_t num_nodes = detail::num_serendipity_nodes(TopDim, Order);

    /// Natural coordinates ξ = (ξ_0, …, ξ_{d−1}) [-] of a point of the reference cell.
    using xi_type = std::array<double, TopDim>;

private:
    /// Natural coordinates ξ̂_i of the nodes, the table of detail::serendipity_nodes.
    static constexpr auto reference_nodes_ = detail::serendipity_nodes<TopDim, Order>();

    /// 2^{−exp}, exact in binary floating point.
    static constexpr double inv_pow2(std::size_t exp) noexcept
    {
        double value = 1.0;
        for (std::size_t i = 0; i < exp; ++i) {
            value *= 0.5;
        }
        return value;
    }

    /// Axis a on which the node at r has ξ̂_a = 0, or TopDim when the node is a corner.
    ///
    /// The exact comparison with 0.0 is safe because the node table holds exactly −1, 0 and +1,
    /// and a degree-2 node has at most one zero coordinate.
    ///
    /// \param r  natural coordinates ξ̂_i of the node
    static constexpr std::size_t zero_axis(const xi_type& r) noexcept
    {
        for (std::size_t j = 0; j < TopDim; ++j) {
            if (r[j] == 0.0) {
                return j;
            }
        }
        return TopDim;
    }

    /// Degree-1 shape function 2^{−d} ∏_k (1 + r_k ξ_k) of the node at r, evaluated at ξ.
    ///
    /// \param r   natural coordinates ξ̂_i of the node
    /// \param xi  natural coordinates ξ of the evaluation point
    static constexpr double multilinear_shape(const xi_type& r, const xi_type& xi) noexcept
    {
        double value = inv_pow2(TopDim);
        for (std::size_t j = 0; j < TopDim; ++j) {
            value *= (1.0 + r[j] * xi[j]);
        }
        return value;
    }

    /// Derivative ∂/∂ξ_k of multilinear_shape, 2^{−d} r_k ∏_{j≠k} (1 + r_j ξ_j), k = deriv_dir.
    ///
    /// \param r          natural coordinates ξ̂_i of the node
    /// \param deriv_dir  axis k of the derivative, k < d (assumed, not checked)
    /// \param xi         natural coordinates ξ of the evaluation point
    static constexpr double
    multilinear_derivative(const xi_type& r, std::size_t deriv_dir, const xi_type& xi) noexcept
    {
        double value = inv_pow2(TopDim) * r[deriv_dir];
        for (std::size_t j = 0; j < TopDim; ++j) {
            if (j == deriv_dir) {
                continue;
            }
            value *= (1.0 + r[j] * xi[j]);
        }
        return value;
    }

    /// Degree-2 corner function 2^{−d} ∏_k (1 + r_k ξ_k) · (Σ_k r_k ξ_k − d + 1) at ξ.
    ///
    /// \param r   natural coordinates ξ̂_i of the corner, every entry ±1
    /// \param xi  natural coordinates ξ of the evaluation point
    static constexpr double corner_shape(const xi_type& r, const xi_type& xi) noexcept
    {
        double prod = 1.0;
        double sum = 0.0;
        for (std::size_t j = 0; j < TopDim; ++j) {
            prod *= (1.0 + r[j] * xi[j]);
            sum += r[j] * xi[j];
        }
        return inv_pow2(TopDim) * prod * (1.0 + sum - static_cast<double>(TopDim));
    }

    /// Derivative ∂/∂ξ_k of corner_shape, with k = deriv_dir.
    ///
    /// ∂N_i/∂ξ_k = 2^{−d} r_k [∏_{j≠k} (1 + r_j ξ_j) · (Σ_j r_j ξ_j − d + 1) + ∏_j (1 + r_j ξ_j)].
    ///
    /// \param r          natural coordinates ξ̂_i of the corner, every entry ±1
    /// \param deriv_dir  axis k of the derivative, k < d (assumed, not checked)
    /// \param xi         natural coordinates ξ of the evaluation point
    static constexpr double
    corner_derivative(const xi_type& r, std::size_t deriv_dir, const xi_type& xi) noexcept
    {
        double prod = 1.0;
        double prod_except = 1.0;
        double sum = 0.0;
        for (std::size_t j = 0; j < TopDim; ++j) {
            const double factor = 1.0 + r[j] * xi[j];
            prod *= factor;
            if (j != deriv_dir) {
                prod_except *= factor;
            }
            sum += r[j] * xi[j];
        }
        const double signed_dir = r[deriv_dir];
        const double tail = 1.0 + sum - static_cast<double>(TopDim);
        return inv_pow2(TopDim) * signed_dir * (prod_except * tail + prod);
    }

    /// Degree-2 mid-edge function 2^{−(d−1)} (1 − ξ_a²) ∏_{k≠a} (1 + r_k ξ_k) at ξ.
    ///
    /// \param r     natural coordinates ξ̂_i of the midpoint, with r_a = 0
    /// \param axis  axis a parallel to the edge, the zero_axis of r
    /// \param xi    natural coordinates ξ of the evaluation point
    static constexpr double
    edge_shape(const xi_type& r, std::size_t axis, const xi_type& xi) noexcept
    {
        double value = inv_pow2(TopDim - 1) * (1.0 - xi[axis] * xi[axis]);
        for (std::size_t j = 0; j < TopDim; ++j) {
            if (j == axis) {
                continue;
            }
            value *= (1.0 + r[j] * xi[j]);
        }
        return value;
    }

    /// Derivative ∂/∂ξ_k of edge_shape, with k = deriv_dir.
    ///
    /// For k = a it is −2^{2−d} ξ_a ∏_{j≠a} (1 + r_j ξ_j). For k ≠ a it is
    /// 2^{1−d} (1 − ξ_a²) r_k ∏_{j≠a,k} (1 + r_j ξ_j).
    ///
    /// \param r          natural coordinates ξ̂_i of the midpoint, with r_a = 0
    /// \param axis       axis a parallel to the edge, the zero_axis of r
    /// \param deriv_dir  axis k of the derivative, k < d (assumed, not checked)
    /// \param xi         natural coordinates ξ of the evaluation point
    static constexpr double edge_derivative(const xi_type& r,
                                            std::size_t axis,
                                            std::size_t deriv_dir,
                                            const xi_type& xi) noexcept
    {
        const double factor = inv_pow2(TopDim - 1);
        double value = 1.0;

        if (deriv_dir == axis) {
            value = -2.0 * xi[axis];
            for (std::size_t j = 0; j < TopDim; ++j) {
                if (j == axis) {
                    continue;
                }
                value *= (1.0 + r[j] * xi[j]);
            }
            return factor * value;
        }

        value = (1.0 - xi[axis] * xi[axis]) * r[deriv_dir];
        for (std::size_t j = 0; j < TopDim; ++j) {
            if (j == axis || j == deriv_dir) {
                continue;
            }
            value *= (1.0 + r[j] * xi[j]);
        }
        return factor * value;
    }

public:
    /// Value N_i(ξ) [-] of shape function i at the natural coordinates ξ.
    ///
    /// \param i   node index
    /// \param xi  natural coordinates ξ of the evaluation point [-]
    /// \pre   i < num_nodes (assumed, not checked)
    constexpr double shape_function(std::size_t i, const xi_type& xi) const noexcept
    {
        const auto r = reference_nodes_[i].coord();

        if constexpr (Order == 1) {
            return multilinear_shape(r, xi);
        } else {
            const auto axis = zero_axis(r);
            if (axis == TopDim) {
                return corner_shape(r, xi);
            }
            return edge_shape(r, axis, xi);
        }
    }

    /// Derivative ∂N_i/∂ξ_k [-] of shape function i with respect to natural coordinate k.
    ///
    /// It is a derivative on the reference cell; the gradient in physical coordinates needs the
    /// inverse Jacobian of the cell map.
    ///
    /// \param i          node index
    /// \param deriv_dir  axis k of the derivative
    /// \param xi         natural coordinates ξ of the evaluation point [-]
    /// \pre   i < num_nodes and deriv_dir < d (assumed, not checked)
    constexpr double
    shape_derivative(std::size_t i, std::size_t deriv_dir, const xi_type& xi) const noexcept
    {
        // The precondition, stated to the optimizer. Without it GCC reports -Warray-bounds in
        // edge_derivative for d = 1, on the path with deriv_dir ≠ axis, that is deriv_dir ≥ d.
        if (i >= num_nodes || deriv_dir >= TopDim)
            std::unreachable();
        const auto r = reference_nodes_[i].coord();

        if constexpr (Order == 1) {
            return multilinear_derivative(r, deriv_dir, xi);
        } else {
            const auto axis = zero_axis(r);
            if (axis == TopDim) {
                return corner_derivative(r, deriv_dir, xi);
            }
            return edge_derivative(r, axis, deriv_dir, xi);
        }
    }

    /// Value Σ_i F[i] N_i(ξ) of the interpolant of the nodal values F at ξ.
    ///
    /// \param F   nodal values in node order, indexable by i < num_nodes, entries convertible
    ///            to double; read only
    /// \param xi  natural coordinates ξ of the evaluation point [-]
    /// \return the interpolated value, in the units of F
    constexpr double interpolate(const auto& F, const xi_type& xi) const noexcept
    {
        double value = 0.0;
        for (std::size_t i = 0; i < num_nodes; ++i) {
            value += F[i] * shape_function(i, xi);
        }
        return value;
    }

    /// Stateless basis.
    constexpr SerendipityBasis() = default;
};

/// Serendipity reference cell on Ω̂ = [−1, 1]^d of degree 1 or 2: nodes, basis and faces.
///
/// With its basis the cell is a reference finite element (K̂, P̂, Σ̂) in the sense of
/// [Ciarlet1978_EllipticFEM]: K̂ = Ω̂, P̂ is spanned by the shape functions of SerendipityBasis and
/// Σ̂ is the evaluation at the reference nodes. Degree 1 has the shape functions of
/// LagrangeCell<2, …, 2> with another node order. Degree 2 gives Quad8 and Hex20
/// [Arnold2011_Serendipity]. A mesh cell (mesh::Serendipity) maps Ω̂ onto a physical cell with
/// these shape functions. All members are static; the object holds no state.
///
/// The faces are the 2d subentities of codimension 1: end points in 1D, edges in 2D and
/// quadrilaterals in 3D. Their numbering differs from that of LagrangeCell; face_nodes states it.
///
/// \tparam TopDim  topological dimension d, 1 ≤ d ≤ 3 (models math::Embeddable)
/// \tparam Order   polynomial degree p, 1 or 2 (checked by the requires clause)
template <std::size_t TopDim, std::size_t Order>
    requires(fall_n::math::Embeddable<TopDim> && (Order == 1 || Order == 2))
class SerendipityCell {
    /// Gauss–Legendre rule with p + 1 points on each of the axes k.
    template <std::size_t... k>
    static auto uniform_rule(std::index_sequence<k...>)
        -> gauss::Legendre<(k < TopDim ? Order + 1 : 0)...>;

public:
    /// Topological dimension d of the reference cell, equal to TopDim.
    static constexpr std::size_t dim = TopDim;
    /// Polynomial degree p, equal to Order.
    static constexpr std::size_t degree = Order;
    /// Number of nodes, num_serendipity_nodes(d, p).
    static constexpr std::size_t num_nodes = detail::num_serendipity_nodes(TopDim, Order);
    /// Number of faces, 2d.
    static constexpr std::size_t num_faces = 2 * TopDim;

    /// Quadrature rule of the cell when the program names none: p + 1 Gauss–Legendre points per
    /// axis.
    using rule_type = decltype(uniform_rule(std::make_index_sequence<TopDim>{}));

    /// Natural coordinates ξ̂_i of the nodes, in the order of detail::serendipity_nodes.
    static constexpr auto reference_nodes = detail::serendipity_nodes<TopDim, Order>();
    /// Shape functions of the cell, shared by every mesh cell of this type.
    static constexpr SerendipityBasis<TopDim, Order> basis{};

    /// Local node indices of one face, in an array of fixed capacity num_nodes.
    struct FaceNodeIndices {
        /// Indices of the face nodes in entries [0, size). Later entries are 0.
        std::array<std::size_t, num_nodes> indices{};
        /// Number of nodes of the face.
        std::size_t size = 0;
    };

    /// Number of nodes of each face: 1 in 1D, 2 or 3 in 2D and 4 or 8 in 3D for degree 1 or 2.
    ///
    /// The unnamed argument is the face index. It is ignored, since every face has the same node
    /// count.
    static constexpr std::size_t num_face_nodes(std::size_t)
    {
        if constexpr (TopDim == 1) {
            return 1;
        } else if constexpr (TopDim == 2) {
            return (Order == 1) ? 2 : 3;
        } else {
            return (Order == 1) ? 4 : 8;
        }
    }

    /// Local node indices of face f.
    ///
    /// With (ξ, η, ζ) = (ξ_0, ξ_1, ξ_2) the faces and their node lists are
    /// - d = 1: face 0 is node 0 (ξ = −1) and face 1 is the last node (ξ = +1);
    /// - d = 2: faces 0, 1, 2, 3 lie on η = −1, ξ = +1, η = +1, ξ = −1. Each lists its end nodes
    ///   in counterclockwise order, with the midpoint between them for degree 2 ({0, 4, 1} for
    ///   face 0);
    /// - d = 3: faces 0 to 5 lie on ζ = −1, ζ = +1, η = −1, ξ = +1, η = +1, ξ = −1. Each lists
    ///   its four corners in cyclic order and, for degree 2, then the midpoints of its edges in
    ///   the same cyclic order.
    /// The list is the node order of SerendipityCell<d − 1, p>, so a face can be bound to that
    /// cell directly. It does not fix an orientation. In 3D the right-hand rule on the corner
    /// order gives the outward normal for faces 1, 2 and 3 and the inward normal for faces 0, 4
    /// and 5.
    ///
    /// \param f  face index
    /// \pre   f < num_faces (assumed, not checked)
    /// \return the node indices and their count
    static constexpr FaceNodeIndices face_nodes(std::size_t f)
    {
        FaceNodeIndices result{};

        if constexpr (TopDim == 1) {
            result.size = 1;
            result.indices[0] = (f == 0) ? 0 : ((Order == 1) ? 1 : 2);
            return result;
        }

        if constexpr (TopDim == 2) {
            if constexpr (Order == 1) {
                constexpr std::array<std::array<std::size_t, 2>, 4> faces{
                    {{0, 1}, {1, 2}, {2, 3}, {3, 0}}};
                result.size = 2;
                for (std::size_t i = 0; i < 2; ++i) {
                    result.indices[i] = faces[f][i];
                }
            } else {
                constexpr std::array<std::array<std::size_t, 3>, 4> faces{
                    {{0, 4, 1}, {1, 5, 2}, {2, 6, 3}, {3, 7, 0}}};
                result.size = 3;
                for (std::size_t i = 0; i < 3; ++i) {
                    result.indices[i] = faces[f][i];
                }
            }
            return result;
        }

        if constexpr (Order == 1) {
            constexpr std::array<std::array<std::size_t, 4>, 6> faces{{{0, 1, 2, 3},
                                                                       {4, 5, 6, 7},
                                                                       {0, 1, 5, 4},
                                                                       {1, 2, 6, 5},
                                                                       {3, 2, 6, 7},
                                                                       {0, 3, 7, 4}}};
            result.size = 4;
            for (std::size_t i = 0; i < 4; ++i) {
                result.indices[i] = faces[f][i];
            }
            return result;
        }

        constexpr std::array<std::array<std::size_t, 8>, 6> faces{{{0, 1, 2, 3, 8, 9, 10, 11},
                                                                   {4, 5, 6, 7, 12, 13, 14, 15},
                                                                   {0, 1, 5, 4, 8, 17, 12, 16},
                                                                   {1, 2, 6, 5, 9, 18, 13, 17},
                                                                   {3, 2, 6, 7, 10, 18, 14, 19},
                                                                   {0, 3, 7, 4, 11, 19, 15, 16}}};

        result.size = 8;
        for (std::size_t i = 0; i < 8; ++i) {
            result.indices[i] = faces[f][i];
        }
        return result;
    }
};

} // namespace fall_n::geom
