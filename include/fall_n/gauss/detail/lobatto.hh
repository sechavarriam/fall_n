#pragma once

/// \file
/// Gauss–Lobatto node and weight tables on [−1, 1] for 1 to 10 points.
///
/// gauss::Lobatto wraps these tables as a quadrature rule.

#include <array>
#include <concepts>

namespace fall_n::gauss::detail {

/// Nodes of the n-point Gauss–Lobatto rule on [−1, 1], in ascending order.
///
/// For n ≥ 2 the nodes are −1, the n − 2 roots of P′_{n−1} and +1, where P_k is the Legendre
/// polynomial of degree k, and the rule is exact to degree 2n − 3. For n = 1 the table holds
/// the midpoint node 0, exact to degree 1, because one point cannot hold both end points.
///
/// \tparam n  number of points. n > 0 is a constraint and n ≤ 10 a static_assert, so both
///            are checked at compile time.
/// \return the n nodes, symmetric about 0, with −1 first and +1 last when n ≥ 2
template<std::size_t n> requires (n > 0)
static consteval std::array<double, n> lobatto_points() {
    // A Lobatto rule needs both end points, so n >= 2. For n = 1 the table returns the
    // midpoint rule (exact to degree 1), which keeps one-point beam integration usable.
    if constexpr (n == 1) {
        return std::array<double, n>{0.00000000000000000000000};
    } else if constexpr (n == 2) {
        return std::array<double, n>{-1.00000000000000000000000, 1.00000000000000000000000};
    } else if constexpr (n == 3) {
        return std::array<double, n>{-1.00000000000000000000000, 0.00000000000000000000000,
                                     1.00000000000000000000000};
    } else if constexpr (n == 4) {
        return std::array<double, n>{-1.00000000000000000000000, -0.44721359549995793928183,
                                     0.44721359549995793928183, 1.00000000000000000000000};
    } else if constexpr (n == 5) {
        return std::array<double, n>{-1.00000000000000000000000, -0.65465367070797714379829,
                                     0.00000000000000000000000, 0.65465367070797714379829,
                                     1.00000000000000000000000};
    } else if constexpr (n == 6) {
        return std::array<double, n>{-1.00000000000000000000000, -0.76505532392946469285100,
                                     -0.28523151648064509631415, 0.28523151648064509631415,
                                     0.76505532392946469285100, 1.00000000000000000000000};
    } else if constexpr (n == 7) {
        return std::array<double, n>{-1.00000000000000000000000, -0.83022389627856692987203,
                                     -0.46884879347071421380377, 0.00000000000000000000000,
                                     0.46884879347071421380377, 0.83022389627856692987203,
                                     1.00000000000000000000000};
    } else if constexpr (n == 8) {
        return std::array<double, n>{-1.00000000000000000000000, -0.87174014850960661533745,
                                     -0.59170018143314230214451, -0.20929921790247886876866,
                                     0.20929921790247886876866, 0.59170018143314230214451,
                                     0.87174014850960661533745, 1.00000000000000000000000};
    } else if constexpr (n == 9) {
        return std::array<double, n>{-1.00000000000000000000000, -0.89975799541146015731235,
                                     -0.67718627951073775344589, -0.36311746382617815871075,
                                     0.00000000000000000000000, 0.36311746382617815871075,
                                     0.67718627951073775344589, 0.89975799541146015731235,
                                     1.00000000000000000000000};
    } else if constexpr (n == 10) {
        return std::array<double, n>{-1.00000000000000000000000, -0.91953390816645881382893,
                                     -0.73877386510550507500311, -0.47792494981044449566118,
                                     -0.16527895766638702462622, 0.16527895766638702462622,
                                     0.47792494981044449566118, 0.73877386510550507500311,
                                     0.91953390816645881382893, 1.00000000000000000000000};
    } else {
        static_assert(false,
                      "Gauss-Lobatto nodes are implemented only for orders 1 through 10.");
    }
}

}  // namespace fall_n::gauss::detail

namespace fall_n::gauss::detail {

/// Weights of the n-point Gauss–Lobatto rule, in the order of the nodes.
///
/// For n ≥ 2, w_i = 2 / (n (n − 1) P_{n−1}(ξ_i)²), which gives 2 / (n (n − 1)) at both end
/// points. For n = 1 the table holds the midpoint weight 2. The weights sum to 2.
///
/// \tparam n  number of points. n > 0 is a constraint and n ≤ 10 a static_assert, so both
///            are checked at compile time.
/// \return the n weights, in the order of lobatto_points<n>()
template<std::size_t n> requires (n > 0)
static consteval std::array<double, n> lobatto_weights() {
    if constexpr (n == 1) {
        return std::array<double, n>{2.000000000000000000000000};
    } else if constexpr (n == 2) {
        return std::array<double, n>{1.000000000000000000000000, 1.000000000000000000000000};
    } else if constexpr (n == 3) {
        return std::array<double, n>{0.333333333333333333333333, 1.333333333333333333333333,
                                     0.333333333333333333333333};
    } else if constexpr (n == 4) {
        return std::array<double, n>{0.166666666666666666666667, 0.833333333333333333333333,
                                     0.833333333333333333333333, 0.166666666666666666666667};
    } else if constexpr (n == 5) {
        return std::array<double, n>{0.100000000000000000000000, 0.544444444444444444444444,
                                     0.711111111111111111111111, 0.544444444444444444444444,
                                     0.100000000000000000000000};
    } else if constexpr (n == 6) {
        return std::array<double, n>{0.066666666666666666666667, 0.378474956297846980316612,
                                     0.554858377035486353016721, 0.554858377035486353016721,
                                     0.378474956297846980316612, 0.066666666666666666666667};
    } else if constexpr (n == 7) {
        return std::array<double, n>{0.047619047619047619047619, 0.276826047361565948010700,
                                     0.431745381209862623417871, 0.487619047619047619047619,
                                     0.431745381209862623417871, 0.276826047361565948010700,
                                     0.047619047619047619047619};
    } else if constexpr (n == 8) {
        return std::array<double, n>{0.035714285714285714285714, 0.210704227143506039382991,
                                     0.341122692483504364764240, 0.412458794658703881567052,
                                     0.412458794658703881567052, 0.341122692483504364764240,
                                     0.210704227143506039382991, 0.035714285714285714285714};
    } else if constexpr (n == 9) {
        return std::array<double, n>{0.027777777777777777777778, 0.165495361560805525046339,
                                     0.274538712500161735280705, 0.346428510973046345115131,
                                     0.371519274376417233560091, 0.346428510973046345115131,
                                     0.274538712500161735280705, 0.165495361560805525046339,
                                     0.027777777777777777777778};
    } else if constexpr (n == 10) {
        return std::array<double, n>{0.022222222222222222222222, 0.133305990851070111126227,
                                     0.224889342063126452119457, 0.292042683679683757875582,
                                     0.327539761183897456656510, 0.327539761183897456656510,
                                     0.292042683679683757875582, 0.224889342063126452119457,
                                     0.133305990851070111126227, 0.022222222222222222222222};
    } else {
        static_assert(false,
                      "Gauss-Lobatto weights are implemented only for orders 1 through 10.");
    }
}

}  // namespace fall_n::gauss::detail
