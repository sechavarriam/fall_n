#ifndef FN_POINT
#define FN_POINT

/// \file
/// Points of an affine space. geom::Point holds the Cartesian coordinates of one point and is the
/// canonical model of the concepts geom::AffinePoint (readable position) and geom::MutablePoint
/// (settable position). Points are neither added nor scaled, and the difference of two points is
/// a vector [Reventos2011_AffineGeometry]. Vertex, Node, IntegrationPoint and MaterialPoint are
/// points with added structure, and all of them model AffinePoint.

#include <array>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <fall_n/math/Embeddable.hh>

#ifdef __clang__ 
  #include <format>
  #include <print>
#endif

namespace fall_n::geom {
  
  /// Point of a Dim-dimensional affine space, stored as Cartesian coordinates in one fixed frame.
  ///
  /// The physical space 𝕖 is a Euclidean affine space. Its points are neither added nor scaled,
  /// and the difference y − x of two points is a vector of the associated vector space 𝔼
  /// [Reventos2011_AffineGeometry]. Point follows this structure and defines no arithmetic, not
  /// even the difference. A client that needs the vector y − x subtracts the arrays coord(). The
  /// stored numbers are the components of the position vector r = x − o, with o the origin of one
  /// global Cartesian frame.
  ///
  /// The class serves two spaces. In physical space it holds a position x ∈ 𝕖, with Dim the
  /// dimension of the space that holds the mesh and coordinates in [L]. On a reference cell it
  /// holds natural coordinates ξ ∈ Ω̂ ⊂ ℝ^d, with Dim = d and coordinates in [-], as in
  /// LagrangeCell::reference_nodes.
  ///
  /// Point is the canonical model of AffinePoint and MutablePoint. Vertex and Node derive from it
  /// and add a mesh identity and degrees of freedom. IntegrationPoint and MaterialPoint model
  /// AffinePoint without deriving from it.
  ///
  /// \tparam Dim  dimension of the affine space, 1 ≤ Dim ≤ 3 (models math::Embeddable)
  template<std::size_t Dim> requires fall_n::math::Embeddable<Dim>
  class Point {
  
      /// Cartesian coordinates x_0, …, x_{Dim−1}. All zero after default construction.
      std::array<double, Dim> coord_{};

    public:

      /// Dimension of the affine space, equal to Dim.
      static constexpr std::size_t dim = Dim;

      // --- Coordinate access ---------------------------------------------------

      /// All Dim coordinates, by const reference, so geometry kernels read them without a copy.
      ///
      /// \return a reference into this point, valid while the point lives
      [[nodiscard]] constexpr const std::array<double, Dim>& coord() const noexcept { return coord_; }
      /// Coordinate i, [L] in physical space and [-] on a reference cell.
      ///
      /// \param i  axis index
      /// \pre   i < Dim (assumed, not checked)
      [[nodiscard]] constexpr double coord(std::size_t i) const noexcept { return coord_[i]; }

      /// Read-only pointer to the Dim contiguous coordinates, valid while the point lives.
      [[nodiscard]] constexpr const double* data() const noexcept { return coord_.data(); }
      /// Pointer to the Dim contiguous coordinates. Writing through it moves the point.
      [[nodiscard]] constexpr double* data() noexcept { return coord_.data(); }

      // --- Coordinate mutation -------------------------------------------------

      /// Sets coordinate i to value.
      ///
      /// \param i      axis index
      /// \param value  new coordinate, [L] in physical space and [-] on a reference cell
      /// \pre   i < Dim (assumed, not checked)
      constexpr void set_coord(std::size_t i, double value) noexcept { coord_[i] = value; }

      /// Sets all Dim coordinates.
      ///
      /// \param coord_array  new coordinates, in axis order
      constexpr void set_coord(const std::array<double, Dim>& coord_array) noexcept {
        coord_ = coord_array;
      }

      // --- Constructors --------------------------------------------------------

      /// Point at the origin of the frame, all coordinates zero.
      constexpr Point() = default;

      /// Point with the given coordinates.
      ///
      /// \param coord_array  coordinates, in axis order
      constexpr Point(std::array<double, Dim> coord_array) noexcept
        : coord_{coord_array} {}

      /// Point with one floating-point coordinate per axis, for example Point<2>(1.0, 2.0).
      ///
      /// Integer arguments do not satisfy the constraint, so Point<2>(1, 2) does not compile.
      ///
      /// \tparam Args  exactly Dim floating-point types (std::floating_point)
      /// \param  args  coordinates in axis order, converted to double
      template<std::floating_point... Args>
        requires (sizeof...(Args) == Dim)
      constexpr Point(Args... args) noexcept
        : coord_{static_cast<double>(args)...} {}
  };

  /// Type whose objects have a position in an affine space, readable as Cartesian coordinates.
  ///
  /// T models AffinePoint when it exposes the dimension T::dim, the coordinate array coord() as
  /// const std::array<double, T::dim>&, one coordinate coord(i) and the contiguous storage
  /// data(). The concept asks for no arithmetic, so a model carries a position and nothing that
  /// adds or scales points [Reventos2011_AffineGeometry]. geom::Point is the canonical model.
  /// Vertex and Node model it through their base class Point. IntegrationPoint models it
  /// directly. MaterialPoint and MaterialSection model it by forwarding the coordinates of the
  /// IntegrationPoint they are bound to.
  ///
  /// \tparam T  candidate point type
  template <typename T>
  concept AffinePoint = requires(T point, const T cpoint) {
      { T::dim } -> std::convertible_to<std::size_t>;
      { cpoint.coord()              } -> std::same_as<const std::array<double, T::dim>&>;
      { cpoint.coord(std::size_t{}) } -> std::convertible_to<double>;
      { cpoint.data()               } -> std::same_as<const double*>;
      { point.data()                } -> std::convertible_to<const double*>;
  };

  /// AffinePoint whose coordinates can also be set, one at a time or all at once.
  ///
  /// T models MutablePoint when it also provides set_coord(i, value) and set_coord(array), both
  /// returning void. geom::Point, Vertex and Node model it. IntegrationPoint does not, because it
  /// has no set_coord(i, value).
  ///
  /// \tparam T  candidate point type
  template <typename T>
  concept MutablePoint = AffinePoint<T> && requires(T point) {
      { point.set_coord(std::size_t{}, double{}) } -> std::same_as<void>;
      { point.set_coord(std::array<double, T::dim>{}) } -> std::same_as<void>;
  };

  // Point models both concepts in every admissible dimension.
  static_assert(AffinePoint<Point<1>>);
  static_assert(AffinePoint<Point<2>>);
  static_assert(AffinePoint<Point<3>>);
  static_assert(MutablePoint<Point<1>>);
  static_assert(MutablePoint<Point<2>>);
  static_assert(MutablePoint<Point<3>>);

}  // namespace fall_n::geom

#endif
