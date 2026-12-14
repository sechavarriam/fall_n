#pragma once

/// \file
/// Fixed quadrature tables on the unit simplex in one, two and three dimensions.
///
/// The unit D-simplex is S_D = {ξ : ξ_k ≥ 0, ξ_1 + ⋯ + ξ_D ≤ 1}, with measure |S_D| = 1/D!
/// (1 for the segment [0, 1], 1/2 for the triangle, 1/6 for the tetrahedron). The weights of
/// every table sum to |S_D|. detail::default_simplex picks the table of gauss::SimplexRule.

#include <array>
#include <cstddef>

namespace fall_n::gauss::detail {

/// Points and weights of a fixed quadrature rule on the unit Dim-simplex.
///
/// The factories below fill it at compile time. The weights exclude any element Jacobian and
/// sum to 1/Dim!.
///
/// \tparam Dim        dimension of the simplex
/// \tparam NumPoints  number of points
template <std::size_t Dim, std::size_t NumPoints>
struct SimplexQuadratureRule {
    using point_type = std::array<double, Dim>; ///< Reference coordinates ξ of one point.

    std::array<point_type , NumPoints> points{}; ///< Points ξ_i, in the order of the table.
    std::array<double, NumPoints> weights{};     ///< Weights w_i, in the order of points.

    static constexpr std::size_t num_points = NumPoints; ///< Number of points.
    static constexpr std::size_t dim        = Dim;       ///< Dimension of the simplex.

    /// Reference coordinates ξ_i of point i. \pre i < NumPoints (assumed, not checked).
    constexpr const point_type& xi(std::size_t i)  const noexcept { return points [i]; }
    /// Weight w_i of point i. \pre i < NumPoints (assumed, not checked).
    constexpr double       weight (std::size_t i)  const noexcept { return weights[i]; }
};


// Factories. Each returns a SimplexQuadratureRule filled at compile time.

// Rules on the segment [0, 1], length 1.

/// Midpoint rule on the segment [0, 1]: one point, exact to degree 1.
inline consteval auto make_simplex_rule_1d_1() {
    SimplexQuadratureRule<1, 1> r;
    r.points [0] = {0.5};
    r.weights[0] = 1.0;
    return r;
}

/// Two-point Gauss–Legendre rule mapped to [0, 1]: points (1 ∓ 1/√3)/2, weights 1/2,
/// exact to degree 3.
inline consteval auto make_simplex_rule_1d_2() {
    SimplexQuadratureRule<1, 2> r;
    r.points [0] = {0.2113248654051871};
    r.points [1] = {0.7886751345948129};
    r.weights[0] = 0.5;
    r.weights[1] = 0.5;
    return r;
}

/// Three-point Gauss–Legendre rule mapped to [0, 1], exact to degree 5.
///
/// The points (1 − √(3/5))/2, 1/2 and (1 + √(3/5))/2 have the weights 5/18, 8/18 and 5/18.
inline consteval auto make_simplex_rule_1d_3() {
    SimplexQuadratureRule<1, 3> r;
    r.points [0] = {0.1127016653792583};
    r.points [1] = {0.5};
    r.points [2] = {0.8872983346207417};
    r.weights[0] = 0.2777777777777778;    // 5/18
    r.weights[1] = 0.4444444444444444;    // 8/18
    r.weights[2] = 0.2777777777777778;    // 5/18
    return r;
}


// Rules on the unit triangle, area 1/2.

/// Centroid rule on the unit triangle: one point (1/3, 1/3), weight 1/2, exact to degree 1.
inline consteval auto make_simplex_rule_2d_1() {
    SimplexQuadratureRule<2, 1> r;
    r.points [0] = {1.0/3.0, 1.0/3.0};
    r.weights[0] = 0.5;
    return r;
}

/// Three-point rule on the unit triangle, exact to degree 2.
///
/// The points (1/6, 1/6), (2/3, 1/6) and (1/6, 2/3) are interior and each has weight 1/6.
inline consteval auto make_simplex_rule_2d_3() {
    SimplexQuadratureRule<2, 3> r;
    r.points [0] = {1.0/6.0, 1.0/6.0};
    r.points [1] = {2.0/3.0, 1.0/6.0};
    r.points [2] = {1.0/6.0, 2.0/3.0};
    r.weights[0] = 1.0/6.0;
    r.weights[1] = 1.0/6.0;
    r.weights[2] = 1.0/6.0;
    return r;
}

/// Four-point Dunavant rule on the unit triangle, exact to degree 3.
///
/// The centroid has the negative weight −9/32. The points (0.6, 0.2), (0.2, 0.6) and
/// (0.2, 0.2) each have weight 25/96.
inline consteval auto make_simplex_rule_2d_4() {
    SimplexQuadratureRule<2, 4> r;
    r.points [0] = {1.0/3.0, 1.0/3.0};
    r.points [1] = {0.6, 0.2};
    r.points [2] = {0.2, 0.6};
    r.points [3] = {0.2, 0.2};
    r.weights[0] = -0.28125;                // = -9/32
    r.weights[1] =  0.26041666666666669;     // = 25/96
    r.weights[2] =  0.26041666666666669;
    r.weights[3] =  0.26041666666666669;
    return r;
}

/// Seven-point Dunavant rule on the unit triangle, exact to degree 5.
///
/// Point 0 is the centroid, with weight 9/80. Points 1 to 3 are the three permutations of
/// the barycentric coordinates (a, a, 1 − 2a), a = (6 + √15)/21, with weight
/// (155 + √15)/2400. Points 4 to 6 permute (b, b, 1 − 2b), b = (6 − √15)/21, with weight
/// (155 − √15)/2400.
/// All weights are positive.
inline consteval auto make_simplex_rule_2d_7() {
    SimplexQuadratureRule<2, 7> r;
    r.points [0] = {0.33333333333333333, 0.33333333333333333};   // centroid
    r.points [1] = {0.47014206410511509, 0.47014206410511509};   // type 1
    r.points [2] = {0.05971587178976982, 0.47014206410511509};
    r.points [3] = {0.47014206410511509, 0.05971587178976982};
    r.points [4] = {0.10128650732345634, 0.10128650732345634};   // type 2
    r.points [5] = {0.79742698535308732, 0.10128650732345634};
    r.points [6] = {0.10128650732345634, 0.79742698535308732};
    r.weights[0] = 0.1125;                                      // = 0.225/2
    r.weights[1] = 0.066197076394253090;
    r.weights[2] = 0.066197076394253090;
    r.weights[3] = 0.066197076394253090;
    r.weights[4] = 0.062969590272413576;
    r.weights[5] = 0.062969590272413576;
    r.weights[6] = 0.062969590272413576;
    return r;
}


// Rules on the unit tetrahedron, volume 1/6.

/// Centroid rule on the unit tetrahedron: one point (1/4, 1/4, 1/4), weight 1/6, exact to
/// degree 1.
inline consteval auto make_simplex_rule_3d_1() {
    SimplexQuadratureRule<3, 1> r;
    r.points [0] = {0.25, 0.25, 0.25};
    r.weights[0] = 1.0/6.0;
    return r;
}

/// Four-point Hammer–Marlowe–Stroud rule on the unit tetrahedron, exact to degree 2.
///
/// The points are the four permutations of the barycentric coordinates (β, α, α, α), with
/// α = (5 − √5)/20 ≈ 0.13819660112501052 (the constant a) and
/// β = (5 + 3√5)/20 ≈ 0.58541019662496845 (the constant b). Every weight is 1/24.
inline consteval auto make_simplex_rule_3d_4() {
    constexpr double a = 0.13819660112501052;
    constexpr double b = 0.58541019662496845;

    SimplexQuadratureRule<3, 4> r;
    r.points [0] = {a, a, a};
    r.points [1] = {b, a, a};
    r.points [2] = {a, b, a};
    r.points [3] = {a, a, b};
    r.weights[0] = 1.0/24.0;
    r.weights[1] = 1.0/24.0;
    r.weights[2] = 1.0/24.0;
    r.weights[3] = 1.0/24.0;
    return r;
}

/// Five-point Keast rule on the unit tetrahedron, exact to degree 3.
///
/// Point 0 is the centroid (1/4, 1/4, 1/4) with the negative weight −2/15. Points 1 to 4
/// are the four permutations of the barycentric coordinates (1/2, 1/6, 1/6, 1/6), each
/// with weight 3/40.
inline consteval auto make_simplex_rule_3d_5() {
    SimplexQuadratureRule<3, 5> r;
    r.points [0] = {0.25,    0.25,    0.25   };
    r.points [1] = {1.0/6.0, 1.0/6.0, 1.0/6.0};
    r.points [2] = {0.5,     1.0/6.0, 1.0/6.0};
    r.points [3] = {1.0/6.0, 0.5,     1.0/6.0};
    r.points [4] = {1.0/6.0, 1.0/6.0, 0.5    };
    r.weights[0] = -2.0/15.0;     // = −0.1333…
    r.weights[1] =  3.0/40.0;     // =  0.075
    r.weights[2] =  3.0/40.0;
    r.weights[3] =  3.0/40.0;
    r.weights[4] =  3.0/40.0;
    return r;
}


/// Table that gauss::SimplexRule uses for a simplex element of dimension Dim and order Order.
///
/// | Dim | Order | Factory                | Points | Exact degree |
/// |-----|-------|------------------------|--------|--------------|
/// | 1   | 1     | make_simplex_rule_1d_1 | 1      | 1            |
/// | 1   | 2     | make_simplex_rule_1d_2 | 2      | 3            |
/// | 2   | 1     | make_simplex_rule_2d_3 | 3      | 2            |
/// | 2   | 2     | make_simplex_rule_2d_7 | 7      | 5            |
/// | 3   | 1     | make_simplex_rule_3d_4 | 4      | 2            |
/// | 3   | 2     | make_simplex_rule_3d_4 | 4      | 2            |
///
/// Every selected table has positive weights. The factories make_simplex_rule_1d_3, _2d_1,
/// _2d_4, _3d_1 and _3d_5 are not selected. For Order 2 in three dimensions the function
/// returns the four-point rule and not the five-point rule of degree 3, whose centroid weight
/// is −2/15.
///
/// \tparam Dim    dimension of the simplex, 1..3
/// \tparam Order  polynomial order of the element, 1 or 2
/// \pre    Pairs outside the table do not compile. Dim > 3 or Order > 2 fails the
///         static_assert. Dim = 0 or Order = 0 makes the return type void, which fails
///         where the result is used.
/// \return the selected SimplexQuadratureRule
template <std::size_t Dim, std::size_t Order>
consteval auto default_simplex() {
    if constexpr (Dim == 1 && Order == 1) {
        return make_simplex_rule_1d_1();      // 1-point, degree 1
    }
    else if constexpr (Dim == 1 && Order == 2) {
        return make_simplex_rule_1d_2();      // 2-point, degree 3
    }
    else if constexpr (Dim == 2 && Order == 1) {
        return make_simplex_rule_2d_3();      // 3-point, degree 2
    }
    else if constexpr (Dim == 2 && Order == 2) {
        return make_simplex_rule_2d_7();      // 7-point, degree 5
    }
    else if constexpr (Dim == 3 && Order == 1) {
        return make_simplex_rule_3d_4();      // 4-point, degree 2
    }
    else if constexpr (Dim == 3 && Order == 2) {
        // The four-point rule (degree 2) has positive weights. The five-point rule
        // (degree 3) has the centroid weight −2/15. Positive quadrature weights do not
        // make the lumped projection weights of a ten-node tetrahedron positive. Its
        // vertex shape functions integrate to −1/120 under any rule exact to degree 2.
        return make_simplex_rule_3d_4();      // 4-point, degree 2
    }
    else {
        static_assert(Dim <= 3 && Order <= 2,
            "No default simplex quadrature rule for this (Dim, Order) pair.");
    }
}


}  // namespace fall_n::gauss::detail
