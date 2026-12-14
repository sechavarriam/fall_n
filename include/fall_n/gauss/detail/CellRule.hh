#pragma once


#include <fall_n/gauss/detail/PointTable.hh>

namespace fall_n::gauss::detail {

//template <std::size_t... n> // n: Number of quadrature points in each direction.
//class CellQuadrature : public Quadrature<(n*...), std::array<geometry::Point<sizeof...(n)>,(n*...)>>  //For nodes as geometry::Point
template <std::size_t... n> 
class CellRule : public PointTable<(n*...), std::array<std::array<double, sizeof...(n)>,(n*...)>> //For nodes as array of coordinates
{ 
  static constexpr std::size_t dim    {sizeof...(n)};

  
public:

  static constexpr std::size_t num_points{(n*...)};

  using point_type      = std::array<double, dim>;
  using PointArray = std::array<point_type , num_points>;

  using Quadr = PointTable<num_points, PointArray>;
  using Quadr::operator();

  static constexpr std::tuple< std::array<double,n>...> axis_points{legendre_points<n>()...}; //Coordinates in each direction.
  static constexpr std::tuple< std::array<double,n>...> axis_weights    {legendre_weights          <n>()...}; //Weights in each direction.

  //using Quadrature;
  //static constexpr std::array<std::size_t,dim> orders {(n-1)...};

  constexpr void fill_weights() noexcept{
    for(std::size_t i = 0; i < num_points; ++i){
        [&]<std::size_t... Is>(std::index_sequence<Is...>){
            Quadr::weights[i] = (std::get<Is>(axis_weights)[fall_n::util::unflatten<n...>(i)[Is]] * ...);
        }(std::make_index_sequence<dim>{});
    };
  };
  
  constexpr void fill_points() noexcept
    {
      for(std::size_t i = 0; i < num_points; ++i){
          [&]<std::size_t... Is>(std::index_sequence<Is...>){
              Quadr::points[i] = std::array{std::get<Is>(axis_points)[fall_n::util::unflatten<n...>(i)[Is]]...};  //Nodes as array of coordinates
              //Quadr::evalPoints_[i].set_coord({std::get<Is>(dir_eval_coords)[utils::list_2_md_index<n...>(i)[Is]]...}); //Nodes as geomety::Point
          }(std::make_index_sequence<dim>{});
      };
    };

  public: 

  // TODO: REVISAR QUE TAN VALIDO ES DEVOLVER UNA REFERENCIA.
  constexpr const point_type& xi(std::size_t i) const noexcept{
    return Quadr::points[i];
  };

  constexpr double weight(std::size_t i) const noexcept{
    return Quadr::weights[i];
  };


    consteval CellRule(){
      fill_weights();
      fill_points();
      };
        
    constexpr ~CellRule () = default;
};


}
