// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Reference simplices S_D = {ξ ∈ ℝ^D : ξ_i ≥ 0, ξ_1 + … + ξ_D ≤ 1} of degree 1 or 2: the node
/// table, the Lagrange basis geom::SimplexBasis in barycentric coordinates and the cell
/// geom::SimplexCell with its faces. Degree 1 gives Line2, Tri3 and Tet4. Degree 2 adds the edge
/// midpoints and gives Line3, Tri6 and Tet10 [Ciarlet1978_EllipticFEM].

#include <array>
#include <cstddef>
#include <type_traits>

#include <fall_n/gauss/ConicalProduct.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/geom/Point.hh>

namespace fall_n::geom::detail {

// ── Node count and node table ──────────────────────────────────────────────────

/// Number of nodes of the Lagrange simplex of dimension D and degree p, C(D + p, D).
///
/// n(D, p) = C(D + p, D) = (D + p)! / (D! p!), the dimension of the space P_p of polynomials of
/// total degree at most p in D variables [Ciarlet1978_EllipticFEM]. That is D + 1 vertices for
/// p = 1 and (D + 1)(D + 2)/2 vertices and edge midpoints for p = 2.
///
/// \param D  dimension of the simplex [-]
/// \param p  polynomial degree [-]
/// \return the node count
consteval std::size_t num_simplex_nodes(std::size_t D, std::size_t p)
{
    // C(D + p, p) as a running product. After step i, result = C(D + p, i + 1), so each
    // division is exact.
    std::size_t result = 1;
    for (std::size_t i = 0; i < p; ++i) {
        result = result * (D + p - i) / (i + 1);
    }
    return result;
}

/// Natural coordinates ξ̂_i of the nodes of the Lagrange simplex of dimension D and degree Order.
///
/// The vertices come first: node 0 at the origin v_0 = 0 and node i at the unit vector v_i = e_i,
/// i = 1, …, D. For degree 2 the edge midpoints (v_a + v_b)/2 follow, one per pair a < b in the
/// lexicographic order (0, 1), (0, 2), …, (D − 1, D). Tri6 thus has nodes 3, 4 and 5 at the
/// midpoints of the edges 0–1, 0–2 and 1–2. mesh::Simplex binds mesh nodes in another order
/// through its ordering permutation.
///
/// Known limitation: only degrees 1 and 2 are tabulated. For any other Order the function
/// returns num_simplex_nodes(D, Order) points, all at the origin.
///
/// \tparam D      dimension of the simplex, 1 ≤ D ≤ 3 (math::Embeddable, enforced by Point<D>)
/// \tparam Order  polynomial degree, 1 or 2
/// \return the nodes as points of S_D
template <std::size_t D, std::size_t Order>
consteval auto simplex_nodes()
{
    constexpr std::size_t N = num_simplex_nodes(D, Order);
    std::array<Point<D>, N> nodes{};

    if constexpr (Order == 1) {
        // Vertex 0: origin (0,0,...,0)
        nodes[0] = Point<D>{};
        // Vertex i (i=1..D): unit vector e_i
        for (std::size_t i = 1; i <= D; ++i) {
            std::array<double, D> c{};
            c[i - 1] = 1.0;
            nodes[i] = Point<D>(c);
        }
    } else if constexpr (Order == 2) {
        // Vertices (same as order 1)
        nodes[0] = Point<D>{};
        for (std::size_t i = 1; i <= D; ++i) {
            std::array<double, D> c{};
            c[i - 1] = 1.0;
            nodes[i] = Point<D>(c);
        }
        // Edge midpoints: for each pair (i, j) with i < j, midpoint = (v_i + v_j) / 2
        std::size_t idx = D + 1;
        for (std::size_t i = 0; i <= D; ++i) {
            for (std::size_t j = i + 1; j <= D; ++j) {
                std::array<double, D> c{};
                for (std::size_t d = 0; d < D; ++d) {
                    c[d] = (nodes[i].coord()[d] + nodes[j].coord()[d]) * 0.5;
                }
                nodes[idx++] = Point<D>(c);
            }
        }
    }

    return nodes;
}

/// Vertices a < b of the edge of a D-simplex whose midpoint is node i, D + 1 ≤ i, in the node
/// order of simplex_nodes.
///
/// \tparam D  dimension of the simplex
/// \param i   index of a midpoint node, D + 1 ≤ i < num_simplex_nodes(D, 2) (assumed, not
///            checked)
/// \return the two vertex indices, a < b
template <std::size_t D>
constexpr std::array<std::size_t, 2> simplex_edge(std::size_t i) noexcept
{
    const std::size_t mid_idx = i - (D + 1);
    std::size_t cnt = 0;
    for (std::size_t a = 0; a <= D; ++a) {
        for (std::size_t b = a + 1; b <= D; ++b) {
            if (cnt == mid_idx) {
                return {a, b};
            }
            ++cnt;
        }
    }
    return {0, 0};
}

} // namespace fall_n::geom::detail

namespace fall_n::geom {

/// Lagrange shape functions of degree 1 or 2 on the reference simplex S_D.
///
/// The barycentric coordinates of ξ ∈ S_D are λ_0 = 1 − ξ_1 − … − ξ_D and λ_i = ξ_i for
/// i = 1, …, D. They sum to 1, and λ_i is 1 at vertex v_i and 0 at the other vertices. The code
/// stores ξ zero-based, so ξ_i = xi[i − 1]. The shape functions are [Ciarlet1978_EllipticFEM]
/// - degree 1: N_i = λ_i for vertex i;
/// - degree 2: N_i = λ_i (2λ_i − 1) for vertex i and N_ab = 4 λ_a λ_b for the midpoint of edge
///   a–b, a < b, in the node order of detail::simplex_nodes.
/// They satisfy N_i(ξ̂_j) = δ_ij and Σ_i N_i = 1. shape_function and shape_derivative, the pair
/// of names that every basis of fall_n::geom uses, evaluate at a point.
///
/// \tparam D      dimension of the simplex, 1 ≤ D ≤ 3. SimplexBasis does not check it;
///                SimplexCell does, through Point<D>.
/// \tparam Order  polynomial degree, 1 or 2 (constraint)
template <std::size_t D, std::size_t Order>
    requires(Order == 1 || Order == 2)
class SimplexBasis {
public:
    /// Dimension D of the simplex.
    static constexpr std::size_t dim = D;
    /// Polynomial degree p, equal to Order.
    static constexpr std::size_t degree = Order;
    /// Number of nodes and of shape functions, num_simplex_nodes(D, p).
    static constexpr std::size_t num_nodes = detail::num_simplex_nodes(D, Order);

    /// Barycentric coordinate λ_i(ξ) [-] of the point with natural coordinates xi.
    ///
    /// λ_0 = 1 − Σ_d ξ_d and λ_i = ξ_i = xi[i − 1] for i = 1, …, D.
    ///
    /// \param i   index of the vertex, 0 ≤ i ≤ D (assumed, not checked)
    /// \param xi  natural coordinates ξ of the point [-]
    static constexpr double barycentric(std::size_t i, const std::array<double, D>& xi) noexcept
    {
        if (i == 0) {
            double sum = 0.0;
            for (std::size_t d = 0; d < D; ++d)
                sum += xi[d];
            return 1.0 - sum;
        }
        return xi[i - 1];
    }

    /// Derivative ∂λ_i/∂ξ_j of barycentric coordinate i, constant on S_D, with j zero-based.
    ///
    /// ∂λ_0/∂ξ_j = −1 for every j, and ∂λ_i/∂ξ_j = δ_{i, j+1} for i ≥ 1 since λ_i = xi[i − 1].
    ///
    /// \param i  index of the vertex, 0 ≤ i ≤ D (assumed, not checked)
    /// \param j  index of the natural coordinate, 0 ≤ j < D (assumed, not checked)
    static constexpr double barycentric_derivative(std::size_t i, std::size_t j) noexcept
    {
        if (i == 0)
            return -1.0;                 // dλ₀/dξ_j = −1  for all j
        return (i == j + 1) ? 1.0 : 0.0; // dλ_i/dξ_j = δ_{i,j+1}
    }

    /// Value N_i(ξ) of shape function i at the point xi.
    ///
    /// \param i   node index, i < num_nodes (assumed, not checked)
    /// \param xi  natural coordinates ξ of the point [-]
    /// \return N_i(ξ) [-]
    constexpr double shape_function(std::size_t i, const std::array<double, D>& xi) const noexcept
    {
        if constexpr (Order == 1) {
            // Linear: N_i = λ_i
            return barycentric(i, xi);
        } else {
            if (i < D + 1) {
                const double L = barycentric(i, xi);
                return L * (2.0 * L - 1.0);
            }
            const auto [a, b] = detail::simplex_edge<D>(i);
            return 4.0 * barycentric(a, xi) * barycentric(b, xi);
        }
    }

    /// Value of ∂N_i/∂ξ_j, the derivative with respect to natural coordinate j, at the point xi.
    ///
    /// Degree 1: ∂N_i/∂ξ_j = ∂λ_i/∂ξ_j, a constant. Degree 2: (4λ_i − 1) ∂λ_i/∂ξ_j for vertex i
    /// and 4 (∂λ_a/∂ξ_j λ_b + λ_a ∂λ_b/∂ξ_j) for the midpoint of edge a–b. The gradient in physical
    /// coordinates needs the inverse Jacobian of the cell map.
    ///
    /// \param i   node index, i < num_nodes (assumed, not checked)
    /// \param j   index of the natural coordinate, 0 ≤ j < D (assumed, not checked)
    /// \param xi  natural coordinates ξ of the point [-]
    /// \return ∂N_i/∂ξ_j [-]
    constexpr double
    shape_derivative(std::size_t i,
                     std::size_t j,
                     [[maybe_unused]] const std::array<double, D>& xi) const noexcept
    {
        if constexpr (Order == 1) {
            // dN_i/dξ_j = dλ_i/dξ_j
            return barycentric_derivative(i, j);
        } else {
            if (i < D + 1) {
                const double L = barycentric(i, xi);
                return (4.0 * L - 1.0) * barycentric_derivative(i, j);
            }
            const auto [a, b] = detail::simplex_edge<D>(i);
            return 4.0 * (barycentric_derivative(a, j) * barycentric(b, xi) +
                          barycentric(a, xi) * barycentric_derivative(b, j));
        }
    }

    /// Value Σ_i F[i] N_i(ξ) of the interpolant of the nodal values F at the point xi.
    ///
    /// \param F   nodal values in node order, indexable by i < num_nodes, entries convertible to
    ///            double; read only
    /// \param xi  natural coordinates ξ of the evaluation point [-]
    /// \return the interpolated value, in the units of F
    constexpr double interpolate(const auto& F, const std::array<double, D>& xi) const noexcept
    {
        double val = 0.0;
        for (std::size_t i = 0; i < num_nodes; ++i) {
            val += F[i] * shape_function(i, xi);
        }
        return val;
    }

    /// Stateless basis.
    constexpr SimplexBasis() = default;
};

/// Lagrange reference simplex S_D of degree 1 or 2: nodes, basis and faces.
///
/// With its basis the cell is the Lagrange reference finite element (K̂, P̂, Σ̂) of
/// [Ciarlet1978_EllipticFEM]: K̂ = S_D, P̂ = P_p (polynomials of total degree at most p) and Σ̂
/// the evaluation at the reference nodes. S_D has the vertices v_0 = 0 and v_i = e_i and the
/// volume 1/D!. A mesh cell (mesh::Simplex) maps S_D onto a physical cell with these shape
/// functions. All members are static; the object holds no state.
///
/// A D-simplex has C(D + 1, k + 1) subsimplices of dimension k. Its faces are the D + 1
/// subsimplices of dimension D − 1, and face f is the one opposite vertex f, spanned by every
/// vertex except v_f.
///
/// \tparam D      dimension of the simplex, 1 ≤ D ≤ 3 (math::Embeddable, enforced by Point<D>)
/// \tparam Order  polynomial degree, 1 or 2 (constraint)
template <std::size_t D, std::size_t Order>
    requires(Order == 1 || Order == 2)
class SimplexCell {
public:
    /// Dimension D of the simplex, its topological dimension.
    static constexpr std::size_t dim = D;
    /// Polynomial degree p, equal to Order.
    static constexpr std::size_t degree = Order;
    /// Number of nodes, num_simplex_nodes(D, p).
    static constexpr std::size_t num_nodes = detail::num_simplex_nodes(D, Order);

    /// Quadrature rule of the cell when the program names none, the one that the Gmsh reader
    /// gives it: gauss::ConicalProduct<3, 3> for the quadratic tetrahedron, and
    /// gauss::SimplexRule<D, p> for the others.
    using rule_type = std::conditional_t<D == 3 && Order == 2,
                                         gauss::ConicalProduct<3, 3>,
                                         gauss::SimplexRule<D, Order>>;

    /// Natural coordinates ξ̂_i of the nodes, in the order of detail::simplex_nodes.
    static constexpr auto reference_nodes = detail::simplex_nodes<D, Order>();
    /// Shape functions of the cell, shared by every mesh cell of this type.
    static constexpr SimplexBasis<D, Order> basis{};

    // ── Subentity topology ──────────────────────────────────────────

    /// Number of faces, D + 1. Face f is the subsimplex opposite vertex f.
    static constexpr std::size_t num_faces = D + 1;
    /// Number of corners, the D + 1 vertices v_0, …, v_D of the simplex.
    static constexpr std::size_t num_corners = D + 1;

    /// Number of nodes of each face, C(D − 1 + p, D − 1): D for degree 1 and D(D + 1)/2 for
    /// degree 2.
    ///
    /// Every face has the same node count, so the face index f is ignored.
    static constexpr std::size_t num_face_nodes(std::size_t /*f*/)
    {
        return detail::num_simplex_nodes(D - 1, Order);
    }

    /// Local node indices of one face, in an array of fixed capacity num_nodes.
    struct FaceNodeIndices {
        /// Indices of the face nodes in entries [0, size). Later entries are 0.
        std::array<std::size_t, num_nodes> indices{};
        /// Number of nodes of the face.
        std::size_t size = 0;
    };

    /// Local node indices of face f, the face opposite vertex f.
    ///
    /// The vertices other than f come first, in increasing order. For degree 2 the midpoints of
    /// the edges a–b with a ≠ f and b ≠ f follow, in the lexicographic order of (a, b). The list
    /// is the node order of SimplexCell<D − 1, Order>, so a face can be bound to that cell
    /// directly. It does not fix an orientation.
    ///
    /// \param f  face index, equal to the index of the opposite vertex
    /// \pre   f ≤ D (assumed, not checked). A larger f lists every node of the cell.
    /// \return the node indices and their count
    static constexpr FaceNodeIndices face_nodes(std::size_t f)
    {
        FaceNodeIndices result{};

        if constexpr (Order == 1) {
            // Vertices except f
            for (std::size_t v = 0; v <= D; ++v) {
                if (v != f)
                    result.indices[result.size++] = v;
            }
        } else if constexpr (Order == 2) {
            // Vertices except f
            for (std::size_t v = 0; v <= D; ++v) {
                if (v != f)
                    result.indices[result.size++] = v;
            }
            // Edge midpoints: include those whose pair (a,b) does NOT contain f
            std::size_t mid_start = D + 1;
            std::size_t mid_idx = 0;
            for (std::size_t a = 0; a <= D; ++a) {
                for (std::size_t b = a + 1; b <= D; ++b) {
                    if (a != f && b != f) {
                        result.indices[result.size++] = mid_start + mid_idx;
                    }
                    ++mid_idx;
                }
            }
        }

        return result;
    }

    /// Stateless cell, constructible only in constant expressions.
    consteval SimplexCell() = default;
};

} // namespace fall_n::geom
