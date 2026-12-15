#ifndef FN_INTEGRATION_POINT
#define FN_INTEGRATION_POINT

#include <algorithm>
#include <concepts>
#include <initializer_list>
#include <iostream>
#include <array>

#include <vtkType.h>

#include <fall_n/math/Embeddable.hh>

namespace fall_n::geom {

template <std::size_t Dim>
class IntegrationPoint{

     // Numerical sample site used by quadrature.  It is intentionally distinct
     // from mesh vertices/nodes even when collocated with them (e.g. Lobatto
     // endpoints), because integration role and nodal-interpolation role are
     // not the same concept.

     using coord_type = std::array<double, Dim>;

     vtkIdType   id_{0};
     coord_type       coord_{};
     double      weight_{0.0};

public:
     static constexpr std::size_t dim = Dim;

     inline constexpr auto id()   const noexcept { return id_; };
     inline constexpr auto set_id(const std::size_t id) noexcept { id_ = id; }; // No deberia ser necesario puesto que el ID se asigna desde constructor.

     inline constexpr const coord_type& coord() const noexcept { return coord_; };
     inline constexpr double coord(const std::size_t i) const noexcept { return coord_[i]; };
     inline constexpr const double* data() const noexcept { return coord_.data(); }
     inline constexpr double* data() noexcept { return coord_.data(); }
     inline constexpr auto weight() const noexcept { return weight_; }

     inline constexpr void set_coord(std::floating_point auto &...coord) noexcept
          requires(sizeof...(coord) == Dim){
          coord_ = {coord...};
     }

     inline constexpr void set_coord(const coord_type &coord) noexcept{
          coord_ = coord;
     }

     inline constexpr void set_coord(const double *coord) noexcept{
          std::copy(coord, coord + Dim, coord_.begin());
     }

     inline constexpr void set_weight(const double weight) noexcept{
          weight_ = weight;
     }

     // Constructors 
     //IntegrationPoint( std::size_t id) noexcept : id_{id} 
     //     {}

     IntegrationPoint() = default;

     ~IntegrationPoint() = default;
};

}  // namespace fall_n::geom



#endif
