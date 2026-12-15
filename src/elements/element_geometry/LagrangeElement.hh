#ifndef FALL_N_LAGRANGIAN_FINITE_ELEMENT
#define FALL_N_LAGRANGIAN_FINITE_ELEMENT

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
#include <vector>

#include "../Node.hh"

#include <fall_n/math/Embeddable.hh>
#include "../../geometry/Cell.hh"
#include "../../geometry/Point.hh"

#include <fall_n/gauss/Legendre.hh>

// ===============================================================================================
// == LagrangeElement Class Definition ===========================================================
// ===============================================================================================

namespace fall_n::mesh {

template <std::size_t Dim, std::size_t... N>
    requires (fall_n::math::Embeddable<Dim> && sizeof...(N) > 0 && sizeof...(N) <= Dim)
class Lagrange
{
  using SpatialArray  = std::array<double, Dim>;          // This is the type of the global coordinates. //TODO: optimizar para caso 1D como double.
  using NaturalArray  = std::array<double, sizeof...(N)>; // This is the type of the reference nodes, and the type of the local (natural) coordinates.

  using Point         = geom::Point   <sizeof...(N)>; // This is the type of the reference nodes, and the type of the local coordinates.
  

public:

  using cell_type = geom::LagrangeCell<N...>;

  static inline constexpr std::size_t dim = Dim;
  static inline constexpr std::size_t tdim = sizeof...(N);

  static inline constexpr std::size_t   num_nodes = (... * N);

  using points_type    = std::array<const geom::Point<dim>*, num_nodes>;
  using coords_type = std::array<const double*, num_nodes>;
  using nodes_type     = std::array<Node<dim>*, num_nodes>;

  std::size_t id_{0};
  // Geometry-only binding used by interpolation and Jacobian evaluation.
  points_type    points_{};
  // Cache raw coordinate pointers to avoid repeated coord() calls
  // inside map_local_point() and evaluate_jacobian().
  coords_type coords_{};
  // Analysis-layer binding used for DoFs, constraints, and PETSc layout.
  nodes_type node_ptrs_{};
  bool      has_nodes_{false};

  std::array<PetscInt , num_nodes> node_ids_{}; // Global node numbers in Plex

private:

  std::array<PetscInt , num_nodes> ordering_{ // default = 0, 1, 2, 3,..., num_nodes - 1
      []<std::size_t... I>(std::index_sequence<I...>){return std::array{static_cast<PetscInt>(I)...};
    }(std::make_index_sequence<num_nodes>{})};

public:

  auto id()             const noexcept { return id_; };
  void set_id(std::size_t id) noexcept { id_ = id; };

  PetscInt                  node  (std::size_t i) const noexcept { return node_ids_[i]; };
  std::span<const PetscInt> node_ids ()              const noexcept { return std::span<const PetscInt>(node_ids_); };
  const geom::Point<dim>& node_point(std::size_t i) const noexcept { return *points_[i]; };
  Node<dim>          &node_p(std::size_t i) const noexcept { return *node_ptrs_[i]; };

  void bind_point(std::size_t i, const geom::Point<dim>* point) noexcept {
    points_[i] = point;
    coords_[i] = point->data();
  };

  void bind_node(std::size_t i, Node<dim> *node) noexcept{
    bind_point(i, node);
    node_ptrs_[i] = node;
    has_nodes_ = true;
  };
  // =================================================================================================

  constexpr inline double shape(std::size_t i, const NaturalArray &X)
  const noexcept { 
    return cell_type::basis.shape_function(ordering_[i])(X);
  };
  
  constexpr inline double shape_derivative(std::size_t i, std::size_t j, const NaturalArray &X) const noexcept{
    return cell_type::basis.shape_derivative(ordering_[i], j)(X);
  };

  constexpr inline auto coords() const noexcept{
    using CoordArray = std::array<std::array<double, num_nodes>, dim>;
    std::size_t i, j;

    CoordArray coords{};
    for (i = 0; i < dim; ++i){
      for (j = 0; j < num_nodes; ++j){
        coords[i][j] = coords_[j][i];
      }
    }
    return coords;
  };

  // map from reference
  constexpr inline SpatialArray position(const NaturalArray &x) const noexcept{

    std::size_t i;
    SpatialArray X{0};
    auto F = coords();

    for (i = 0; i < dim; ++i)
      X[i] = cell_type::basis.interpolate(F[i], x);
    return X;
  };

  //constexpr inline auto map_local_point(const Point &x) const noexcept { return map_local_point(x.coord()); };

  constexpr inline auto jacobian(const NaturalArray &X) const noexcept
  {
    //Eigen::Matrix<double, dim, dim> J = Eigen::Matrix<double, dim, dim>::Zero(); // REVISAR DIMENSION. OPTIMIZAR SI ES ESCALAR.
    Eigen::Matrix<double, dim, tdim> J = Eigen::Matrix<double, dim, tdim>::Zero(); // REVISAR DIMENSION. OPTIMIZAR SI ES ESCALAR.

    for (std::size_t k = 0; k < num_nodes; ++k){
      const auto* x = coords_[k];
      for (std::size_t i = 0; i < dim; ++i){
        for (std::size_t j = 0; j < tdim; ++j){
          J(i, j) += (x[i] * shape_derivative(k, j, X));
        }
      }
    }
    return J;
  };

  //constexpr inline auto evaluate_jacobian(const Point &X) const noexcept { return evaluate_jacobian(X.coord()); };

  constexpr inline auto detJ(const NaturalArray &X) const noexcept
    requires (tdim == dim)
  {
    return jacobian(X).determinant();
  };

  // Constructor
  constexpr Lagrange() = default;

  // Binds every node: coordinates for the geometry and pointers for the analysis layer.
  constexpr explicit Lagrange(const nodes_type& nodes) {
    for (std::size_t i = 0; i < num_nodes; ++i) {
      bind_node(i, nodes[i]);
    }
  };

  constexpr Lagrange(std::size_t tag, std::ranges::input_range auto&& node_ids)
    requires(std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>) : id_{tag}
  {
    std::ranges::copy(node_ids, node_ids_.begin());
  };

  constexpr Lagrange(std::size_t tag, std::ranges::input_range auto&& node_ids,
                            std::ranges::input_range auto&& local_ordering)
    requires(std::same_as<std::ranges::range_value_t<decltype(node_ids)>, PetscInt>) : id_{tag} {
    std::ranges::copy(node_ids, node_ids_.begin());
    std::ranges::copy(local_ordering, ordering_.begin());
  };


  // Copy and Move Constructors and Assignment Operators
  constexpr Lagrange(const Lagrange &other) = default;

  constexpr Lagrange(Lagrange &&other) = default;

  constexpr Lagrange &operator=(const Lagrange &other) = default;

  constexpr Lagrange &operator=(Lagrange &&other) = default;
  constexpr ~Lagrange() = default;

}; // === END OF LagrangeElement Class Definition ====================================================

}  // namespace fall_n::mesh

namespace fall_n::mesh::detail {

// Family trait: true only for specializations of LagrangeElement.
template <typename T>
inline constexpr bool is_lagrange_element = false;

template <std::size_t Dim, std::size_t... N>
inline constexpr bool is_lagrange_element<Lagrange<Dim, N...>> = true;

template <typename T>
concept LagrangeFamily = is_lagrange_element<std::remove_cvref_t<T>>;

}  // namespace fall_n::mesh::detail

// =================================================================================================
// =================================================================================================
// =================================================================================================

#endif
