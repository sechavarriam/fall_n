#pragma once

/// \file
/// Gauss–Radau node and weight tables on [−1, 1] for 1 to 10 points, and gauss::Endpoint.
///
/// The tables hold the rule with the node −1. detail::radau_points and detail::radau_weights
/// reflect them for the rule with the node +1. gauss::Radau wraps both as a quadrature rule.

#include <array>
#include <concepts>

namespace fall_n::gauss {

/// End point of [−1, 1] that a Gauss–Radau rule with at least two points has as a node.
///
/// A one-point rule of this library is the midpoint rule and has neither end point.
enum class Endpoint {
    left,  ///< The rule has the node ξ = −1, its first point.
    right  ///< The rule has the node ξ = +1, its last point.
};

}  // namespace fall_n::gauss

namespace fall_n::gauss::detail {

/// Nodes of the n-point Gauss–Radau rule on [−1, 1] with the node −1, in ascending order.
///
/// For n ≥ 2 the nodes are −1 and the n − 1 roots of (P_{n−1}(ξ) + P_n(ξ)) / (1 + ξ), where
/// P_k is the Legendre polynomial of degree k, and the rule is exact to degree 2n − 2. For
/// n = 1 the table holds the midpoint node 0, exact to degree 1, and not the one-point
/// rule at the end point, which is exact to degree 0.
///
/// \tparam n  number of points. n > 0 is a constraint and n ≤ 10 a static_assert, so both
///            are checked at compile time.
/// \return the n nodes, ascending, with −1 first when n ≥ 2
template<std::size_t n> requires (n > 0)
static consteval std::array<double, n> radau_left_points() {
    // The classical one-point Radau rule sits at the end point and is exact to degree 0.
    // For n = 1 the table returns the midpoint rule instead (exact to degree 1).
    if constexpr (n == 1) {
        return std::array<double, n>{0.00000000000000000000000};
    } else if constexpr (n == 2) {
        return std::array<double, n>{-1.00000000000000000000000, 0.33333333333333333333333};
    } else if constexpr (n == 3) {
        return std::array<double, n>{-1.00000000000000000000000, -0.28989794855663561963946,
                                     0.68989794855663561963946};
    } else if constexpr (n == 4) {
        return std::array<double, n>{-1.00000000000000000000000, -0.57531892352169411205048,
                                     0.18106627111853057827015, 0.82282408097459210520891};
    } else if constexpr (n == 5) {
        return std::array<double, n>{-1.00000000000000000000000, -0.72048027131243889569583,
                                     -0.16718086473783364011340, 0.44631397272375234463991,
                                     0.88579160777096463561376};
    } else if constexpr (n == 6) {
        return std::array<double, n>{-1.00000000000000000000000, -0.80292982840234714775300,
                                     -0.39092854670727218902923, 0.12405037950522771198997,
                                     0.60397316425278365492842, 0.92038028589706251531839};
    } else if constexpr (n == 7) {
        return std::array<double, n>{-1.00000000000000000000000, -0.85389134263948222970375,
                                     -0.53846772406010900183377, -0.11734303754310026416279,
                                     0.32603061943769140180589, 0.70384280066303141630005,
                                     0.94136714568043021605590};
    } else if constexpr (n == 8) {
        return std::array<double, n>{-1.00000000000000000000000, -0.88747487892615570706870,
                                     -0.63951861652621527002484, -0.29475056577366072525590,
                                     0.09430725266111076600290, 0.46842035443082106304642,
                                     0.77064189367819153618072, 0.95504122712257500378235};
    } else if constexpr (n == 9) {
        return std::array<double, n>{-1.00000000000000000000000, -0.91073208942006029853376,
                                     -0.71126748591570885702956, -0.42635048571113896210263,
                                     -0.09037336960685329806492, 0.25613567083345539513829,
                                     0.57138304120873848328492, 0.81735278420041208799252,
                                     0.96444016970527309637359};
    } else if constexpr (n == 10) {
        return std::array<double, n>{-1.00000000000000000000000, -0.92748437423358107811767,
                                     -0.76384204242000259961543, -0.52564603037007922936539,
                                     -0.23623446939058804927846, 0.07605919783797813023371,
                                     0.38066484014472436588076, 0.64776668767400943627365,
                                     0.85122522058160791072816, 0.97117518070224690273434};
    } else {
        static_assert(false,
                      "Gauss-Radau nodes are implemented only for orders 1 through 10.");
    }
}

/// Nodes of the n-point Gauss–Radau rule on [−1, 1] with the given end point, ascending.
///
/// The left rule is radau_left_points<n>(). The right rule is its reflection,
/// ξ_i^right = −ξ_{n−1−i}^left, so +1 is its last node when n ≥ 2.
///
/// \tparam n         number of points, 1..10, checked at compile time
/// \tparam endpoint  end point that is a node, Endpoint::left by default
/// \return the n nodes in ascending order
template<std::size_t n, Endpoint endpoint = Endpoint::left> requires (n > 0)
static consteval std::array<double, n> radau_points() {
    if constexpr (endpoint == Endpoint::left) {
        return radau_left_points<n>();
    } else {
        auto left = radau_left_points<n>();
        std::array<double, n> right{};
        for (std::size_t i = 0; i < n; ++i) {
            right[i] = -left[n - 1 - i];
        }
        return right;
    }
}

}  // namespace fall_n::gauss::detail

namespace fall_n::gauss::detail {

/// Weights of the n-point Gauss–Radau rule with the node −1, in the order of the nodes.
///
/// For n ≥ 2, w_0 = 2/n² at ξ_0 = −1 and w_i = (1 − ξ_i) / (n² P_{n−1}(ξ_i)²) at the other
/// nodes. For n = 1 the table holds the midpoint weight 2. The weights sum to 2.
///
/// \tparam n  number of points. n > 0 is a constraint and n ≤ 10 a static_assert, so both
///            are checked at compile time.
/// \return the n weights, in the order of radau_left_points<n>()
template<std::size_t n> requires (n > 0)
static consteval std::array<double, n> radau_left_weights() {
    if constexpr (n == 1) {
        return std::array<double, n>{2.000000000000000000000000};
    } else if constexpr (n == 2) {
        return std::array<double, n>{0.500000000000000000000000, 1.500000000000000000000000};
    } else if constexpr (n == 3) {
        return std::array<double, n>{0.222222222222222222222222, 1.024971652376843227677627,
                                     0.752806125400934550100151};
    } else if constexpr (n == 4) {
        return std::array<double, n>{0.125000000000000000000000, 0.657688639960119487888999,
                                     0.776386937686343761560489, 0.440924422353536750550512};
    } else if constexpr (n == 5) {
        return std::array<double, n>{0.080000000000000000000000, 0.446207802167141488805120,
                                     0.623653045951482508163709, 0.562712030298924120384345,
                                     0.287427121582451882646824};
    } else if constexpr (n == 6) {
        return std::array<double, n>{0.055555555555555555555556, 0.319640753220510966545780,
                                     0.485387188468969916159073, 0.520926783189574982570229,
                                     0.416901334311907738959406, 0.201588385253480840209201};
    } else if constexpr (n == 7) {
        return std::array<double, n>{0.040816326530612244897959, 0.239227489225312405787077,
                                     0.380949873644231153805386, 0.447109829014566469499349,
                                     0.424703779005955608398308, 0.318204231467301481744062,
                                     0.148988471112020635866498};
    } else if constexpr (n == 8) {
        return std::array<double, n>{0.031250000000000000000000, 0.185358154802979278540728,
                                     0.304130620646785128975744, 0.376517545389118556572129,
                                     0.391572167452493593082500, 0.347014795634501280228676,
                                     0.249647901329864963257869, 0.114508814744257199342354};
    } else if constexpr (n == 9) {
        return std::array<double, n>{0.024691358024691358024691, 0.147654019046315385819588,
                                     0.247189378204593052361362, 0.316843775670437978338000,
                                     0.348273002772966594071991, 0.337693966975929585803724,
                                     0.286386696357231171146706, 0.200553298024551957421165,
                                     0.090714504923282917012893};
    } else if constexpr (n == 10) {
        return std::array<double, n>{0.020000000000000000000000, 0.120296670557481631517311,
                                     0.204270131879000675555789, 0.268194837841178696058554,
                                     0.305859287724422621016275, 0.313582457226938376695903,
                                     0.290610164832918311146863, 0.239193431714379713376572,
                                     0.164376012736921475701682, 0.073617005486758498931051};
    } else {
        static_assert(false,
                      "Gauss-Radau weights are implemented only for orders 1 through 10.");
    }
}

/// Weights of the n-point Gauss–Radau rule with the given end point, in the order of its nodes.
///
/// The left rule is radau_left_weights<n>(). The right rule reverses them,
/// w_i^right = w_{n−1−i}^left, to match the reflected nodes of radau_points.
///
/// \tparam n         number of points, 1..10, checked at compile time
/// \tparam endpoint  end point that is a node, Endpoint::left by default
/// \return the n weights, in the order of radau_points<n, endpoint>()
template<std::size_t n, Endpoint endpoint = Endpoint::left> requires (n > 0)
static consteval std::array<double, n> radau_weights() {
    if constexpr (endpoint == Endpoint::left) {
        return radau_left_weights<n>();
    } else {
        auto left = radau_left_weights<n>();
        std::array<double, n> right{};
        for (std::size_t i = 0; i < n; ++i) {
            right[i] = left[n - 1 - i];
        }
        return right;
    }
}

}  // namespace fall_n::gauss::detail
