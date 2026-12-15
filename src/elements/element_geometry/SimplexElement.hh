#ifndef FALL_N_SIMPLEX_ELEMENT_HH
#define FALL_N_SIMPLEX_ELEMENT_HH

// =============================================================================
//  SimplexElement.hh — Simplex finite element + integration strategy
// =============================================================================
//
//  SimplexElement<Dim, TopDim, Order>
//    Dim    : embedding spatial dimension (1, 2, or 3)
//    TopDim : topological dimension of the simplex (1 = segment, 2 = tri, 3 = tet)
//    Order  : polynomial order (1 = linear, 2 = quadratic)
//
//  Example instantiations:
//    SimplexElement<3, 3, 1>  — linear tetrahedron in 3D           (4 nodes)
//    SimplexElement<3, 3, 2>  — quadratic tetrahedron in 3D       (10 nodes)
//    SimplexElement<3, 2, 1>  — linear triangle in 3D (face)       (3 nodes)
//    SimplexElement<3, 2, 2>  — quadratic triangle in 3D (face)    (6 nodes)
//    SimplexElement<2, 2, 1>  — linear triangle in 2D              (3 nodes)
//    SimplexElement<2, 1, 1>  — linear segment in 2D (edge)        (2 nodes)
//
//  SimplexIntegrator<TopDim, Order>
//    Wraps a SimplexQuadratureRule and exposes the interface expected
//    by ElementGeometry's OwningModel.
//
// =============================================================================

#include <array>
#include <cstddef>
#include <memory>
#include <algorithm>
#include <span>
#include <ranges>
#include <type_traits>

#include "../Node.hh"

#include <fall_n/math/Embeddable.hh>
#include "../../geometry/SimplexCell.hh"
#include "../../geometry/Point.hh"

#include <fall_n/gauss/SimplexRule.hh>


// =============================================================================
//  SimplexElement<Dim, TopDim, Order>
// =============================================================================

namespace fall_n::mesh {

template <std::size_t Dim, std::size_t TopDim, std::size_t Order>
    requires (fall_n::math::Embeddable<TopDim> && TopDim <= Dim)
class Simplex
{
    using SpatialArray = std::array<double, Dim>;
    using NaturalArray = std::array<double, TopDim>;

public:

    using cell_type = geom::SimplexCell<TopDim, Order>;

    static inline constexpr std::size_t dim             = Dim;
    static inline constexpr std::size_t tdim = TopDim;
    static inline constexpr std::size_t degree           = Order;
    static inline constexpr std::size_t num_nodes       = geom::detail::num_simplex_nodes(TopDim, Order);

    using points_type    = std::array<const geom::Point<dim>*, num_nodes>;
    using coords_type = std::array<const double*, num_nodes>;
    using nodes_type     = std::array<Node<dim>*, num_nodes>;

    std::size_t id_{0};
    // Geometry-only binding used by interpolation and Jacobian evaluation.
    points_type points_{};
    // Cache raw coordinate pointers to avoid repeated coord() calls
    // inside map_local_point() and evaluate_jacobian().
    coords_type coords_{};
    // Analysis-layer binding used for DoFs, constraints, and PETSc layout.
    nodes_type node_ptrs_{};
    bool has_nodes_{false};

    std::array<PetscInt, num_nodes> node_ids_{}; // Global node numbers in Plex

private:

    std::array<PetscInt, num_nodes> ordering_{
        []<std::size_t... I>(std::index_sequence<I...>) {
            return std::array{static_cast<PetscInt>(I)...};
        }(std::make_index_sequence<num_nodes>{})
    };

public:

    auto id()                      const noexcept { return id_; }
    void set_id(std::size_t id)          noexcept { id_ = id; }

    PetscInt                  node  (std::size_t i) const noexcept { return node_ids_[i]; }
    std::span<const PetscInt> node_ids ()              const noexcept { return std::span<const PetscInt>(node_ids_); }
    const geom::Point<dim>& node_point(std::size_t i) const noexcept { return *points_[i]; }
    Node<dim>&          node_p(std::size_t i) const noexcept { return *node_ptrs_[i]; }

    void bind_point(std::size_t i, const geom::Point<dim>* point) noexcept {
        points_[i] = point;
        coords_[i] = point->data();
    }

    void bind_node(std::size_t i, Node<dim>* node) noexcept {
        bind_point(i, node);
        node_ptrs_[i] = node;
        has_nodes_ = true;
    }

    // ─── Shape functions ────────────────────────────────────────────────

    constexpr inline double shape(std::size_t i, const NaturalArray& X) const noexcept {
        return cell_type::basis.shape_function(ordering_[i])(X);
    }

    constexpr inline double shape_derivative(std::size_t i, std::size_t j, const NaturalArray& X) const noexcept {
        return cell_type::basis.shape_function_derivative(ordering_[i], j)(X);
    }

    // ─── Coordinate utilities ───────────────────────────────────────────

    constexpr inline auto coords() const noexcept {
        using CoordArray = std::array<std::array<double, num_nodes>, dim>;
        CoordArray coords{};
        for (std::size_t i = 0; i < dim; ++i) {
            for (std::size_t j = 0; j < num_nodes; ++j) {
                coords[i][j] = coords_[j][i];
            }
        }
        return coords;
    }

    /// Map from reference simplex to physical space: x = ∑ N_i(ξ) · x_i
    constexpr inline SpatialArray position(const NaturalArray& xi) const noexcept {
        SpatialArray X{};
        auto F = coords();
        for (std::size_t i = 0; i < dim; ++i) {
            X[i] = cell_type::basis.interpolate(F[i], xi);
        }
        return X;
    }

    /// Evaluate the Jacobian matrix J_{ij} = ∂x_i / ∂ξ_j  (dim × topological_dim)
    constexpr inline auto jacobian(const NaturalArray& X) const noexcept {
        Eigen::Matrix<double, dim, tdim> J =
            Eigen::Matrix<double, dim, tdim>::Zero();

        for (std::size_t k = 0; k < num_nodes; ++k) {
            const auto* x = coords_[k];
            for (std::size_t i = 0; i < dim; ++i) {
                for (std::size_t j = 0; j < tdim; ++j) {
                    J(i, j) += x[i] * shape_derivative(k, j, X);
                }
            }
        }
        return J;
    }

    constexpr inline auto detJ(const NaturalArray& X) const noexcept
        requires (tdim == dim)
    {
        return jacobian(X).determinant();
    }

    // ─── Constructors ───────────────────────────────────────────────────

    constexpr Simplex() = default;

    // Binds every node: coordinates for the geometry and pointers for the analysis layer.
    constexpr explicit Simplex(const nodes_type& nodes)
    {
        for (std::size_t i = 0; i < num_nodes; ++i) {
            bind_node(i, nodes[i]);
        }
    }

    constexpr Simplex(std::size_t tag, std::ranges::input_range auto&& node_ids)
        requires (std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>)
        : id_{tag}
    {
        std::ranges::copy(node_ids, node_ids_.begin());
    }

    constexpr Simplex(std::size_t tag, std::ranges::input_range auto&& node_ids,
                             std::ranges::input_range auto&& local_ordering)
        requires (std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>)
        : id_{tag}
    {
        std::ranges::copy(node_ids, node_ids_.begin());
        std::ranges::copy(local_ordering, ordering_.begin());
    }

    // Copy / move
    constexpr Simplex(const Simplex&)            = default;
    constexpr Simplex(Simplex&&)                 = default;
    constexpr Simplex& operator=(const Simplex&) = default;
    constexpr Simplex& operator=(Simplex&&)      = default;
    constexpr ~Simplex()                                = default;
};


}  // namespace fall_n::mesh

namespace fall_n::mesh::detail {

// Family trait: true only for specializations of SimplexElement.
template <typename T>
inline constexpr bool is_simplex_element = false;

template <std::size_t Dim, std::size_t TopDim, std::size_t Order>
inline constexpr bool is_simplex_element<Simplex<Dim, TopDim, Order>> = true;

template <typename T>
concept SimplexFamily = is_simplex_element<std::remove_cvref_t<T>>;

}  // namespace fall_n::mesh::detail


#endif // FALL_N_SIMPLEX_ELEMENT_HH
