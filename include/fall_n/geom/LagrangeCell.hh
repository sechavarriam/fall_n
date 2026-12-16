#pragma once

/// \file
/// Tensor-product Lagrange reference cells on [−1, 1]^d. geom::LagrangeCell<n...> has the n_k
/// nodes of detail::equispaced_nodes along axis k and the basis geom::LagrangeBasis.
/// detail::Subentities gives the compile-time topology of its faces, edges and corners. Nodes are
/// numbered with the first axis fastest (util::unflatten). Line2, Quad4, Quad9, Hex8 and Hex27 are
/// LagrangeCell<2>, <2, 2>, <3, 3>, <2, 2, 2> and <3, 3, 3> [Hughes2000_FEMlinearStaticDynamic].

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <petscsnes.h>
#include <ranges>
#include <tuple>


#include <fall_n/geom/Point.hh>
#include <fall_n/math/Embeddable.hh>


#include <fall_n/util/index.hh>
#include <fall_n/geom/LagrangeBasis.hh>

namespace fall_n::geom::detail {

// ── Lattice of equispaced nodes on [−1, 1]^d ─────────────────────────────────────────────────

/// Spacing Δ = 2/(n − 1) of n equispaced nodes on [−1, 1], or 0 for a single node.
///
/// \param n  number of nodes along the axis [-]
/// \return Δ [-]
/// \pre n ≥ 1 (assumed, not checked). n = 0 returns −2.
static inline constexpr double spacing(int n ) {
  constexpr double interval_size = 2.0;
  if (n == 1)
    return 0.0;
  return interval_size / (n - 1);
};

/// Natural coordinates ξ of the lattice node with multi-index (i_0, …, i_{d−1}).
///
/// ξ_k = −1 + i_k Δ_k with Δ_k = spacing(n_k), so i_k = 0 gives −1 and i_k = n_k − 1 gives +1.
///
/// \tparam dimensions  number of nodes n_k along each axis, one value per axis. These are node
///                     counts, not spatial dimensions; their number is d.
/// \param index_ijk    multi-index of the node, 0 ≤ i_k < n_k (assumed, not checked)
/// \return the d natural coordinates of the node [-]
template <std::size_t... dimensions> 
static inline constexpr std::array<double, sizeof...(dimensions)>  
node_xi(std::array<std::size_t, sizeof...(dimensions)> index_ijk)
{ 
  constexpr std::size_t dim =  sizeof...(dimensions);

  // Holds the node counts n_k first; the loop replaces each one by ξ_k.
  std::array<double,dim> coordinates{dimensions...};

  for(std::size_t position = 0; position < dim; ++position){
    coordinates[position] = - 1 + index_ijk[position]*spacing(coordinates[position]);
  };

  return coordinates;
};

/// The Ni equispaced nodes ξ_i = −1 + i Δ, i = 0, …, Ni − 1, of the interval [−1, 1].
///
/// Δ = 2/(Ni − 1), so the first node is −1 and the last +1 (Ni ≥ 2). LagrangeCell builds the
/// one-dimensional Lagrange basis of each axis on these nodes. Known limitation: the node
/// placement is fixed. Gauss–Lobatto or other node families cannot be chosen.
///
/// \tparam Ni  number of nodes, Ni ≥ 1 (not checked). For Ni = 1 the single node is ξ = −1.
/// \return the Ni node coordinates in increasing order [-]
template <std::size_t Ni>
static inline constexpr auto equispaced_nodes() 
{
  std::array<double, Ni> coordinates;
  for (std::size_t i = 0; i < Ni; ++i) coordinates[i] = -1 + i * spacing(Ni);

  return coordinates;
};

/// Lattice node with multi-index md_array, as a geom::Point of the reference cell.
///
/// \tparam n         number of nodes n_k along each axis
/// \param  md_array  multi-index (i_0, …, i_{d−1}), 0 ≤ i_k < n_k (assumed, not checked)
/// \return the point with natural coordinates node_xi<n...>(md_array) [-]
template <std::size_t... n>
static inline constexpr Point<sizeof...(n)> lattice_point(std::array<std::size_t,sizeof...(n)> md_array){
  return Point<sizeof...(n)>(node_xi<n ...>(md_array));
};

// =================================================================================================
// == Subentity topology of tensor-product cells ===================================================
// =================================================================================================
//
//  A subentity of dimension s of a cell of topological dimension d = sizeof...(n) fixes
//  c = d − s axes (c is the codimension), each at one of its two ends. Its index is
//
//    c_index · 2^c + Σ_k s_k 2^k,
//
//  where c_index is the rank of the set of fixed axes among the c-element subsets of
//  {0, …, d − 1} in lexicographic order, and s_k ∈ {0, 1} is the side of the k-th fixed axis in
//  increasing axis order (0 at ξ = −1, 1 at ξ = +1). Hence
//    faces (c = 1)          :  2 a + s, with a the fixed axis
//    edges of a 3D cell     :  4 p + 2 s_1 + s_0, with p the rank of the fixed pair (a_0 < a_1)
//                              among (0, 1), (0, 2), (1, 2), and s_0, s_1 the sides of a_0, a_1
//    vertices (c = d)       :  s_0 + 2 s_1 + 4 s_2 + …
//  The cell itself (c = 0) is not a subentity here; Subentities requires s < d.
//  Every table is computed at compile time (constexpr and consteval).
//
// =================================================================================================



    // ── Combinatorial helpers (constexpr) ────────────────────────────────

    /// Binomial coefficient C(n, k), or 0 when k > n.
    ///
    /// \param n_  size of the set n
    /// \param k_  size of the subsets k
    /// \return C(n, k)
    consteval std::size_t binomial(std::size_t n_, std::size_t k_) {
        if (k_ > n_) return 0;
        if (k_ == 0 || k_ == n_) return 1;
        std::size_t result = 1;
        for (std::size_t i = 0; i < k_; ++i) {
            // After this step result = C(n, i + 1), so the division is exact.
            result = result * (n_ - i) / (i + 1);
        }
        return result;
    }

    /// Number of subentities of dimension s of a d-dimensional cube, C(d, c)·2^c with c = d − s.
    ///
    /// For a hexahedron it gives 6 faces, 12 edges and 8 vertices.
    ///
    /// \param top_dim  topological dimension d of the cell
    /// \param sub_dim  dimension s of the subentities
    /// \pre sub_dim ≤ top_dim (assumed, not checked)
    consteval std::size_t num_subentities(std::size_t top_dim, std::size_t sub_dim) {
        std::size_t codim = top_dim - sub_dim;
        std::size_t pow2 = 1;
        for (std::size_t i = 0; i < codim; ++i) pow2 *= 2;
        return binomial(top_dim, codim) * pow2;
    }

    /// Compile-time tables of the subentities of dimension sub_dim of LagrangeCell<N...>.
    ///
    /// The parent cell has topological dimension d = sizeof...(N), N_k nodes along axis k and
    /// ∏ N_k nodes in all, numbered with the first axis fastest,
    /// flat = i_0 + N_0 (i_1 + N_1 (i_2 + …)) (util::flatten). Subentity indices follow the
    /// convention stated above. Every member is static.
    ///
    /// \tparam sub_dim  dimension s of the subentities: 0 vertices, 1 edges, 2 faces of a 3D cell.
    ///                  s < d is checked by the requires clause.
    /// \tparam N        number of nodes N_k along each axis of the parent cell
    template <std::size_t sub_dim, std::size_t... N>
    requires (sub_dim < sizeof...(N))
    struct Subentities {
        
        /// Topological dimension d of the parent cell.
        static constexpr std::size_t top_dim    = sizeof...(N);
        /// Codimension c = d − s, the number of fixed axes of each subentity.
        static constexpr std::size_t codim      = top_dim - sub_dim;
        /// Number of axes of the parent cell, equal to top_dim.
        static constexpr std::size_t num_axes   = top_dim;
        /// Extents of the node lattice of the parent cell: N_k nodes along axis k [-]. These are
        /// node counts, not dimensions.
        static constexpr auto        extents       = std::array<std::size_t, top_dim>{N...};
        /// Number of nodes of the parent cell, ∏ N_k.
        static constexpr std::size_t total_nodes = (N * ...);

        /// Number of subentities of dimension s, num_subentities(d, s).
        static constexpr std::size_t count = num_subentities(top_dim, sub_dim);

        /// Largest node count among the subentities, the value stored in max_nodes.
        ///
        /// When all N_k are equal every subentity of one dimension has the same node count;
        /// otherwise the count varies. NodeIndices does not use it: its capacity is
        /// total_nodes.
        static consteval std::size_t compute_max_nodes() {
            // The subentity with the most nodes fixes the axes with the smallest N_k and keeps
            // the largest product on its free axes. All counts are computed and the largest kept.
            std::size_t max_n = 0;
            for (std::size_t i = 0; i < count; ++i) {
                std::size_t nn = num_nodes(i);
                if (nn > max_n) max_n = nn;
            }
            return max_n;
        }

        /// Fixed axes and sides of one subentity, as decode returns them.
        struct FixedAxes {
            /// Fixed axes in increasing order. Entries [0, num_fixed) are used; the rest are 0.
            std::array<std::size_t, top_dim> fixed_axes{};
            /// Side of each fixed axis: 0 at ξ = −1 (node index 0), 1 at ξ = +1 (index N_k − 1).
            std::array<std::size_t, top_dim> sides{};
            /// Number of fixed axes, equal to codim.
            std::size_t num_fixed = 0;
        };

        /// Fixed axes and sides of subentity subentity_index.
        ///
        /// The index is combo_index · 2^c + side_bits. combo_index ranks the set of fixed axes
        /// among the C(d, c) axis sets in lexicographic order, and bit k of side_bits is the side
        /// of the k-th fixed axis.
        ///
        /// \param subentity_index  subentity index
        /// \pre   subentity_index < count (assumed, not checked)
        static consteval FixedAxes decode(std::size_t subentity_index) {
            FixedAxes spec{};
            spec.num_fixed = codim;

            std::size_t pow2_codim = 1;
            for (std::size_t i = 0; i < codim; ++i) pow2_codim *= 2;

            std::size_t combo_index = subentity_index / pow2_codim;
            std::size_t side_bits   = subentity_index % pow2_codim;

            // Advance from the first axis set {0, 1, ..., codim-1} to the combo_index-th one in
            // lexicographic order.
            std::array<std::size_t, top_dim> combo{};
            for (std::size_t k = 0; k < codim; ++k) combo[k] = k;
            
            for (std::size_t skip = 0; skip < combo_index; ++skip) {
                // Next combination in lexicographic order.
                std::size_t k = codim;
                while (k > 0) {
                    --k;
                    if (combo[k] < top_dim - codim + k) {
                        ++combo[k];
                        for (std::size_t j = k + 1; j < codim; ++j)
                            combo[j] = combo[j - 1] + 1;
                        break;
                    }
                }
            }

            for (std::size_t k = 0; k < codim; ++k) {
                spec.fixed_axes[k] = combo[k];
                spec.sides[k] = (side_bits >> k) & 1;
            }

            return spec;
        }

        /// Number of nodes of subentity i, the product of N_k over its free axes.
        ///
        /// \param i  subentity index, i < count (assumed, not checked)
        static consteval std::size_t num_nodes(std::size_t i) {
            auto spec = decode(i);
            std::size_t product = 1;
            for (std::size_t d = 0; d < top_dim; ++d) {
                bool is_fixed = false;
                for (std::size_t k = 0; k < codim; ++k)
                    if (spec.fixed_axes[k] == d) { is_fixed = true; break; }
                if (!is_fixed) product *= extents[d];
            }
            return product;
        }

        /// Largest number of nodes of any subentity of dimension s.
        static constexpr std::size_t max_nodes = compute_max_nodes();

        /// Flat node indices of one subentity, in an array of fixed capacity total_nodes.
        struct NodeIndices {
            /// Indices into the node numbering of the parent cell, in entries [0, size). Later
            /// entries are 0.
            std::array<std::size_t, total_nodes> indices{};
            /// Number of nodes of the subentity.
            std::size_t size = 0;
        };

        /// Flat indices of the parent nodes that lie on subentity subentity_idx.
        ///
        /// The nodes are listed with the first free axis fastest. That is the node order of
        /// LagrangeCell<N_{a_0}, N_{a_1}, …> over the free axes a_0 < a_1 < …, so a face can be
        /// bound to the lower-dimensional cell that free_extents gives. The order does not fix an
        /// orientation.
        ///
        /// \param subentity_idx  subentity index, < count (assumed, not checked)
        /// \return the node indices and their count
        static consteval NodeIndices node_indices(std::size_t subentity_idx) {
            NodeIndices result{};
            auto spec = decode(subentity_idx);

            // Free axes and their node counts.
            std::array<std::size_t, top_dim> free_axes{};
            std::array<std::size_t, top_dim> free_extents{};
            std::size_t num_free = 0;

            for (std::size_t d = 0; d < top_dim; ++d) {
                bool is_fixed = false;
                for (std::size_t k = 0; k < codim; ++k)
                    if (spec.fixed_axes[k] == d) { is_fixed = true; break; }
                if (!is_fixed) {
                    free_axes[num_free] = d;
                    free_extents[num_free] = extents[d];
                    ++num_free;
                }
            }

            // Number of nodes on the subentity.
            std::size_t free_total = 1;
            for (std::size_t f = 0; f < num_free; ++f) free_total *= free_extents[f];

            // Visit every multi-index over the free axes, first free axis fastest.
            for (std::size_t flat_free = 0; flat_free < free_total; ++flat_free) {
                // Multi-index over all axes of the parent cell.
                std::array<std::size_t, top_dim> md_idx{};

                // Fixed axes sit at index 0 or N_k − 1.
                for (std::size_t k = 0; k < codim; ++k)
                    md_idx[spec.fixed_axes[k]] = spec.sides[k] * (extents[spec.fixed_axes[k]] - 1);

                // Split flat_free into the free-axis indices, first free axis fastest.
                std::size_t remainder = flat_free;
                for (std::size_t f = 0; f < num_free; ++f) {
                    md_idx[free_axes[f]] = remainder % free_extents[f];
                    remainder /= free_extents[f];
                }

                // Flat index in the parent cell: i0 + N0*(i1 + N1*(...)).
                std::size_t flat = 0;
                std::size_t stride = 1;
                for (std::size_t d = 0; d < top_dim; ++d) {
                    flat += md_idx[d] * stride;
                    stride *= extents[d];
                }

                result.indices[result.size++] = flat;
            }

            return result;
        }

        /// Node counts along the free axes of one subentity, the extents of its own node lattice.
        struct FreeExtents {
            /// N_k of the free axes in increasing axis order [-]. Entries [0, num_free) are used;
            /// the rest are 0.
            std::array<std::size_t, top_dim> free_extents{};
            /// Number of free axes, equal to sub_dim.
            std::size_t num_free = 0;
        };

        /// Node counts along the free axes of subentity subentity_idx, as a FreeExtents.
        ///
        /// They are the template arguments of the LagrangeCell of the subentity. mesh::Cell
        /// builds the cell of a face and its Gauss–Legendre rule from them.
        ///
        /// \param subentity_idx  subentity index, < count (assumed, not checked)
        /// \return the counts N_k of the free axes in increasing axis order and their number
        static consteval FreeExtents free_extents(std::size_t subentity_idx) {
            FreeExtents result{};
            auto spec = decode(subentity_idx);
            for (std::size_t d = 0; d < top_dim; ++d) {
                bool is_fixed = false;
                for (std::size_t k = 0; k < codim; ++k)
                    if (spec.fixed_axes[k] == d) { is_fixed = true; break; }
                if (!is_fixed) {
                    result.free_extents[result.num_free++] = extents[d];
                }
            }
            return result;
        }
    };




}  // namespace fall_n::geom::detail

namespace fall_n::geom {

/// Tensor-product Lagrange reference cell on Ω̂ = [−1, 1]^d with n_k equispaced nodes on axis k.
///
/// The nodes form the lattice ξ̂_I = (−1 + i_0 Δ_0, …, −1 + i_{d−1} Δ_{d−1}), Δ_k = 2/(n_k − 1),
/// numbered with the first axis fastest. The shape functions are the tensor products
/// N_I(ξ) = ∏_k L^{(k)}_{i_k}(ξ_k) of one-dimensional Lagrange polynomials of degree n_k − 1
/// [Hughes2000_FEMlinearStaticDynamic]. With its basis the cell is the Lagrange reference finite
/// element (K̂, P̂, Σ̂) of [Ciarlet1978_EllipticFEM]: K̂ = Ω̂, P̂ is spanned by the products of
/// polynomials of degree n_k − 1 in ξ_k, and Σ̂ is the evaluation at the lattice nodes. A mesh
/// cell (mesh::Lagrange) maps Ω̂ onto a physical cell with these shape functions.
///
/// The name refers to Lagrange interpolation, not to a Lagrangian kinematic description. All
/// data is static and computed at compile time, so every mesh cell of one type shares it.
///
/// \tparam n  number of nodes n_k ≥ 1 along each axis k, one value per axis: 2 for a linear axis,
///            3 for a quadratic one. Their number d is the topological dimension, 1 ≤ d ≤ 3,
///            which point_type = Point<d> enforces through math::Embeddable.
template <std::size_t... n>
class LagrangeCell {

  /// Topological dimension d = sizeof...(n). Private; detail::Subentities carries it as top_dim.
  static constexpr std::size_t dim    {sizeof...(n)};
  /// Number of nodes ∏ n_k.
  static constexpr std::size_t num_nodes_{(n*...)};

  /// Point of the reference cell, geom::Point<d>, with natural coordinates in [-].
  using point_type = Point<dim>;
  /// Natural coordinates of a point of the reference cell as an array, std::array<double, d>.
  using coord_type = std::array<double, dim>;
  
  /// Tensor-product Lagrange basis on the given node counts per axis.
  template<std::size_t... num_nodes_in_each_direction>
  using basis_type = fall_n::geom::LagrangeBasis<num_nodes_in_each_direction...>;

public:  
  /// Natural coordinates ξ̂_I of the nodes, numbered with the first axis fastest (util::unflatten).
  static constexpr std::array<point_type, num_nodes_> reference_nodes = []() consteval {
    std::array<point_type, num_nodes_> nodes;
    for (std::size_t i = 0; i < num_nodes_; ++i) nodes[i] = detail::lattice_point<n...>(fall_n::util::unflatten<n...>(i));
    return nodes;
  }();
  
  /// Shape functions of the cell: the tensor product of one Lagrange basis per axis, each on
  /// the nodes detail::equispaced_nodes<n_k>(). Shared by every mesh cell of this type.
  static constexpr basis_type<n...> basis{detail::equispaced_nodes<n>()...};

  // ── Subentity topology (compile-time) ──────────────────────────────
  /// Tables of the subentities of dimension sub_dim: 0 vertices, 1 edges, 2 faces of a 3D cell.
  ///
  /// \tparam sub_dim  dimension s < d, checked by the requires clause
  template <std::size_t sub_dim>
  requires (sub_dim < dim)
  using subentity_type = detail::Subentities<sub_dim, n...>;

  /// Faces, the subentities of codimension 1: end points in 1D, edges in 2D, quadrilaterals in 3D.
  ///
  /// Face 2a + s lies on ξ_a = −1 for s = 0 and on ξ_a = +1 for s = 1.
  using faces_type    = subentity_type<dim - 1>;
  /// Corners of the cell, its 2^d subentities of dimension 0. Corner s_0 + 2 s_1 + 4 s_2 lies at
  /// ξ_k = −1 + 2 s_k. They are called corners because geom::Vertex denotes any geometric
  /// node, mid-edge and interior nodes included.
  using corners_type = subentity_type<0>;

  /// Number of faces, 2d.
  static constexpr std::size_t num_faces    = faces_type::count;
  /// Number of corners, 2^d (corners_type::count).
  static constexpr std::size_t num_corners = corners_type::count;

  /// Local node indices of face f, in the node order of the LagrangeCell of the face.
  ///
  /// Evaluated at compile time, so f must be a constant expression. mesh::Cell builds a run-time
  /// table from it.
  ///
  /// \param f  face index, f < num_faces (assumed, not checked)
  /// \return faces_type::node_indices(f), the indices and their count
  static consteval auto face_nodes(std::size_t f) { return faces_type::node_indices(f); }
  /// Node counts along the free axes of face f, the template arguments of the face's own cell.
  ///
  /// \param f  face index, f < num_faces (assumed, not checked)
  /// \return faces_type::free_extents(f), the counts and their number d − 1
  static consteval auto face_extents(std::size_t f) { return faces_type::free_extents(f); }

  /// Stateless cell, constructible only in constant expressions.
  consteval LagrangeCell() = default;
  /// Destroys the cell. It owns no resources.
  constexpr ~LagrangeCell() = default;
};


// ==================================================================================================

}  // namespace fall_n::geom
