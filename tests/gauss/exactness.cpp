// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Verifies that every quadrature rule in src/numerics/numerical_integration integrates
// monomials exactly up to its declared degree p and misses at degree p + 1.
//
// Rules: the beam-axis line families (Gauss-Legendre with 1 to 20 points, Gauss-Lobatto and
// left and right Gauss-Radau with 1 to 10 points), tensor-product Gauss-Legendre cells in 2D
// and 3D, the fixed simplex rules of SimplexQuadrature.hh (through SimplexIntegrator, and
// directly for the rules no SimplexIntegrator selects), and the Stroud conical product rules
// on the segment, the triangle and the tetrahedron.
//
// Error measure: |Q(f) - I(f)| / I(|f|), the quadrature error over the integral of |f| on
// the reference cell. Odd monomials, whose integral vanishes on [-1, 1], are then measured
// on the same scale as the even ones.
//
// Exact integrals: on [-1, 1], 2 / (k + 1) for even k and 0 for odd k; on the reference
// simplex {x_i >= 0, sum x_i <= 1} of dimension D, a! b! c! / (a + b + c + D)!
// (Eisenberg and Malvern 1973).
//
// First miss of the line and cell rules: the remainder terms of Abramowitz and Stegun (1964),
// 25.4.29 (Gauss-Legendre), 25.4.31 (Radau) and 25.4.32 (Lobatto). For f = x^(p+1) the
// derivative in the remainder is the constant (p+1)!, so the remainder is the exact value of
// I(f) - Q(f), sign included. Matching it identifies the rule, not only its degree.

#include "doctest.h"

#include "record.hh"

#include <Eigen/Dense>

#include <fall_n/gauss/Family.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/gauss/detail/simplex.hh>
#include <fall_n/gauss/ConicalProduct.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Coords = std::span<const double>;

// Exactness: with nodes and weights rounded to double (unit roundoff u = 1.1e-16), a term
// w x^k carries the node rounding times k, k - 1 product roundings and the weight rounding,
// and the sum adds one rounding per point, so |Q - I| <= (3k/2 + n + 1) u sum |w_i x_i^k|.
// For the line rules (k <= 39, n <= 20) that is at most 9e-15 of I(|f|); correctly rounded
// tables stay near 1e-15 in practice. The conical product rules compute their nodes by an
// eigensolver, accurate to a few u.
constexpr double exact_rtol = 1.0e-14;

// Remainder match: the miss of x^(p+1) is computed as a difference of two O(1) sums, so its
// relative accuracy is the rounding of those sums over the miss. The smallest miss is that of
// 20-point Gauss-Legendre, 5.7e-11 of I(|f|), which leaves about 1e-5; 1e-4 keeps a margin.
constexpr double remainder_rtol = 1.0e-4;

// Simplex rules have no closed-form remainder here: their first miss must exceed the
// exactness tolerance by eight orders of magnitude to count as a miss and not as rounding
// (the smallest observed is 1.6e-5, the 5-point conical rule on the segment).
constexpr double miss_floor = 1.0e-6;

// Checks |observed - reference| <= tol and writes the verification record.
void verify(const std::string& quantity,
            double observed,
            double reference,
            double tol,
            std::string_view source)
{
    INFO(quantity << ": observed " << observed << ", reference " << reference << ", tol " << tol);
    CHECK(fall_n::test::record({.test = "gauss.exactness",
                                .quantity = quantity,
                                .observed = observed,
                                .reference = reference,
                                .tol = tol,
                                .source = source}));
}

// x^k by repeated products, the same result on every platform.
double power(double x, int k)
{
    double r = 1.0;
    for (int i = 0; i < k; ++i)
        r *= x;
    return r;
}

double factorial(int n)
{
    double r = 1.0;
    for (int i = 2; i <= n; ++i)
        r *= i;
    return r;
}

// Integrals of x^k and of |x^k| over [-1, 1].
double line_integral(int k)
{
    return k % 2 == 0 ? 2.0 / (k + 1) : 0.0;
}
double line_scale(int k)
{
    return 2.0 / (k + 1);
}

// ── Remainders I(f) - Q(f) for f = x^(p+1) ──────────────────────────────────────────

// Gauss-Legendre, n points, f = x^(2n): A&S 25.4.29,
//   R = 2^(2n+1) (n!)^4 / ((2n+1) ((2n)!)^3) f^(2n),  f^(2n) = (2n)!.
double legendre_remainder(int n)
{
    return std::pow(2.0, 2 * n + 1) * std::pow(factorial(n), 4) /
           ((2 * n + 1) * std::pow(factorial(2 * n), 2));
}

// Gauss-Lobatto, n >= 2 points, f = x^(2n-2): A&S 25.4.32,
//   R = -n (n-1)^3 2^(2n-1) ((n-2)!)^4 / ((2n-1) ((2n-2)!)^3) f^(2n-2),  f^(2n-2) = (2n-2)!.
double lobatto_remainder(int n)
{
    return -n * std::pow(n - 1.0, 3) * std::pow(2.0, 2 * n - 1) * std::pow(factorial(n - 2), 4) /
           ((2 * n - 1) * std::pow(factorial(2 * n - 2), 2));
}

// Gauss-Radau with the node -1, n points, f = x^(2n-1): A&S 25.4.31,
//   R = 2^(2n-1) n ((n-1)!)^4 / ((2n-1)!)^3 f^(2n-1),  f^(2n-1) = (2n-1)!.
// The rule with the node +1 is its mirror image; for the odd f its remainder changes sign.
double radau_remainder(int n)
{
    return std::pow(2.0, 2 * n - 1) * n * std::pow(factorial(n - 1), 4) /
           std::pow(factorial(2 * n - 1), 2);
}

// ── Line rules ──────────────────────────────────────────────────────────────────────

struct LineScan {
    int achieved = -1;  // highest degree up to which every monomial is exact
    double worst = 0.0; // largest error at degrees <= declared
    double miss = 0.0;  // I - Q for x^(declared + 1)
};

template <typename Rule>
LineScan scan_line(int declared)
{
    const Rule rule{};
    LineScan s;
    bool exact = true;
    for (int k = 0; k <= declared + 3; ++k) {
        const double q = rule([k](Coords x) { return power(x[0], k); });
        const double err = std::abs(q - line_integral(k)) / line_scale(k);
        if (k <= declared)
            s.worst = std::max(s.worst, err);
        if (k == declared + 1)
            s.miss = line_integral(k) - q;
        exact = exact && err <= exact_rtol;
        if (exact)
            s.achieved = k;
    }
    return s;
}

struct FamilyInfo {
    std::string_view name;
    std::string_view source; // where the remainder comes from
};

template <fall_n::gauss::Family family>
constexpr FamilyInfo family_info()
{
    using enum fall_n::gauss::Family;
    if constexpr (family == legendre) {
        return {"Gauss-Legendre", "Abramowitz and Stegun (1964) 25.4.29"};
    } else if constexpr (family == lobatto) {
        return {"Gauss-Lobatto", "Abramowitz and Stegun (1964) 25.4.32"};
    } else if constexpr (family == radau_left) {
        return {"left Gauss-Radau", "Abramowitz and Stegun (1964) 25.4.31"};
    } else {
        return {"right Gauss-Radau", "Abramowitz and Stegun (1964) 25.4.31, mirrored"};
    }
}

// Degree of exactness from theory. The one-point Lobatto and Radau members of the library
// are the midpoint rule (node 0, weight 2), degree 1.
template <fall_n::gauss::Family family>
int theory_degree(int n)
{
    using enum fall_n::gauss::Family;
    if (family == legendre || n == 1)
        return 2 * n - 1;
    if (family == lobatto)
        return 2 * n - 3;
    return 2 * n - 2;
}

template <fall_n::gauss::Family family>
double line_remainder(int n)
{
    using enum fall_n::gauss::Family;
    if (family == legendre || n == 1)
        return legendre_remainder(n);
    if (family == lobatto)
        return lobatto_remainder(n);
    if (family == radau_left)
        return radau_remainder(n);
    return -radau_remainder(n);
}

template <fall_n::gauss::Family family, std::size_t n>
void check_line_rule()
{
    using Rule = fall_n::gauss::FamilyRule<family, n>;
    constexpr int points = static_cast<int>(n);
    constexpr int declared = fall_n::gauss::FamilyTraits<family, n>::exact_degree;
    constexpr FamilyInfo info = family_info<family>();

    const LineScan s = scan_line<Rule>(declared);
    const double remainder = line_remainder<family>(points);
    const std::string rule =
        std::format("{} {} {}", info.name, points, points == 1 ? "point" : "points");

    INFO(rule << ": declared degree " << declared << ", achieved " << s.achieved);
    CHECK(declared == theory_degree<family>(points));
    CHECK(s.achieved == declared);
    verify(std::format("{}: worst error up to degree {}", rule, declared), s.worst, 0.0, exact_rtol,
           "exact");
    verify(std::format("{}: miss at degree {} over the remainder", rule, declared + 1),
           s.miss / remainder, 1.0, remainder_rtol, info.source);
}

template <fall_n::gauss::Family family, std::size_t... n>
void check_line_family(std::index_sequence<n...>)
{
    (check_line_rule<family, n + 1>(), ...);
}

// ── Tensor-product cells ────────────────────────────────────────────────────────────

// Q(x^a y^b z^c) on [-1, 1]^D.
template <typename Rule, std::size_t D>
double integrate_cell(const Rule& rule, const std::array<int, D>& a)
{
    return rule([&a](Coords x) {
        double f = 1.0;
        for (std::size_t i = 0; i < D; ++i)
            f *= power(x[i], a[i]);
        return f;
    });
}

// Exact for x^a y^b z^c with a_i <= 2 n_i - 1 on every axis; x_i^(2 n_i) alone misses by the
// one-dimensional remainder times 2^(D-1), the exact integral of 1 over the other axes.
template <std::size_t... n>
void check_cell_rule()
{
    constexpr std::size_t D = sizeof...(n);
    constexpr std::array<int, D> points{static_cast<int>(n)...};
    const fall_n::gauss::Legendre<n...> rule{};

    std::string label = "Gauss-Legendre cell";
    for (std::size_t i = 0; i < D; ++i)
        label += std::format("{}{}", i == 0 ? " " : "x", points[i]);

    // Every exponent tuple of the exact box, as a mixed-radix count.
    std::size_t combos = 1;
    for (const int p : points)
        combos *= static_cast<std::size_t>(2 * p);
    double worst = 0.0;
    for (std::size_t flat = 0; flat < combos; ++flat) {
        std::array<int, D> a{};
        std::size_t rest = flat;
        double exact = 1.0;
        double scale = 1.0;
        for (std::size_t i = 0; i < D; ++i) {
            const auto radix = static_cast<std::size_t>(2 * points[i]);
            a[i] = static_cast<int>(rest % radix);
            rest /= radix;
            exact *= line_integral(a[i]);
            scale *= line_scale(a[i]);
        }
        worst = std::max(worst, std::abs(integrate_cell(rule, a) - exact) / scale);
    }

    // Ratio of the miss to the remainder on each axis; keep the one farthest from 1.
    double ratio = 1.0;
    for (std::size_t i = 0; i < D; ++i) {
        std::array<int, D> a{};
        a[i] = 2 * points[i];
        const double others = std::pow(2.0, static_cast<double>(D - 1));
        const double miss = line_integral(a[i]) * others - integrate_cell(rule, a);
        const double r = miss / (legendre_remainder(points[i]) * others);
        if (std::abs(r - 1.0) > std::abs(ratio - 1.0))
            ratio = r;
    }

    verify(label + ": worst error up to degree 2n - 1 on each axis", worst, 0.0, exact_rtol,
           "exact");
    verify(label + ": miss at degree 2n on each axis over the remainder", ratio, 1.0,
           remainder_rtol, "Abramowitz and Stegun (1964) 25.4.29");
}

// ── Simplex rules ───────────────────────────────────────────────────────────────────

// Every exponent tuple of total degree q in D dimensions.
template <std::size_t D>
std::vector<std::array<int, D>> exponents(int q)
{
    std::vector<std::array<int, D>> out;
    std::array<int, D> a{};
    const auto fill = [&](auto&& self, std::size_t axis, int left) -> void {
        if (axis + 1 == D) {
            a[axis] = left;
            out.push_back(a);
            return;
        }
        for (int e = left; e >= 0; --e) {
            a[axis] = e;
            self(self, axis + 1, left - e);
        }
    };
    fill(fill, 0, q);
    return out;
}

// Integral of x^a y^b z^c over the reference D-simplex (Eisenberg and Malvern 1973).
template <std::size_t D>
double simplex_integral(const std::array<int, D>& a)
{
    int q = 0;
    double num = 1.0;
    for (const int e : a) {
        num *= factorial(e);
        q += e;
    }
    return num / factorial(q + static_cast<int>(D));
}

struct SimplexScan {
    int achieved = -1;
    double worst = 0.0; // largest error at degrees <= declared
    double miss = 0.0;  // largest error at degree declared + 1
};

// `integrate(f)` returns the rule's sum of w_i f(x_i).
template <std::size_t D, typename Integrate>
SimplexScan scan_simplex(const Integrate& integrate, int declared)
{
    SimplexScan s;
    bool exact = true;
    for (int q = 0; q <= declared + 3; ++q) {
        double err = 0.0;
        for (const auto& a : exponents<D>(q)) {
            const double value = integrate([&a](Coords x) {
                double f = 1.0;
                for (std::size_t i = 0; i < D; ++i)
                    f *= power(x[i], a[i]);
                return f;
            });
            const double exact_value = simplex_integral(a);
            err = std::max(err, std::abs(value - exact_value) / exact_value);
        }
        if (q <= declared)
            s.worst = std::max(s.worst, err);
        if (q == declared + 1)
            s.miss = err;
        exact = exact && err <= exact_rtol;
        if (exact)
            s.achieved = q;
    }
    return s;
}

template <std::size_t D, typename Integrate>
void check_simplex_rule(const std::string& rule,
                        const Integrate& integrate,
                        int declared,
                        std::string_view source)
{
    const SimplexScan s = scan_simplex<D>(integrate, declared);
    INFO(rule << ": declared degree " << declared << ", achieved " << s.achieved
              << ", miss at the next degree " << s.miss);
    CHECK(s.miss >= miss_floor);
    verify(std::format("{}: worst error up to degree {}", rule, declared), s.worst, 0.0, exact_rtol,
           "exact");
    verify(rule + ": degree of exactness", s.achieved, declared, 0.0, source);
}

// A rule object of SimplexQuadrature.hh, summed point by point.
template <typename Rule>
auto sum_over(const Rule& rule)
{
    return [&rule](auto&& f) {
        double sum = 0.0;
        for (std::size_t i = 0; i < Rule::num_points; ++i) {
            const auto& x = rule.xi(i);
            sum += rule.weight(i) * f(Coords{x.data(), x.size()});
        }
        return sum;
    };
}

// An integrator class, through its call operator.
template <typename Integrator>
auto call_operator()
{
    return [](auto&& f) { return Integrator{}(f); };
}

template <std::size_t D, std::size_t Order>
void check_simplex_integrator(int declared, std::string_view source)
{
    check_simplex_rule<D>(std::format("SimplexIntegrator<{}, {}>", D, Order),
                          call_operator<fall_n::gauss::SimplexRule<D, Order>>(), declared, source);
}

template <std::size_t D, std::size_t... n>
void check_conical_family(std::index_sequence<n...>)
{
    (check_simplex_rule<D>(std::format("ConicalProductIntegrator<{}, {}>", D, n + 1),
                           call_operator<fall_n::gauss::ConicalProduct<D, n + 1>>(),
                           static_cast<int>(2 * (n + 1) - 1), "Stroud (1971)"),
     ...);
}

} // namespace

TEST_CASE("Gauss-Legendre line rules are exact to degree 2n - 1 and miss at 2n")
{
    check_line_family<fall_n::gauss::Family::legendre>(std::make_index_sequence<20>{});
}

TEST_CASE("Gauss-Lobatto line rules are exact to degree 2n - 3 and miss at 2n - 2")
{
    check_line_family<fall_n::gauss::Family::lobatto>(std::make_index_sequence<10>{});
}

TEST_CASE("Gauss-Radau line rules are exact to degree 2n - 2 and miss at 2n - 1")
{
    SUBCASE("node at the left end")
    {
        check_line_family<fall_n::gauss::Family::radau_left>(std::make_index_sequence<10>{});
    }
    SUBCASE("node at the right end")
    {
        check_line_family<fall_n::gauss::Family::radau_right>(std::make_index_sequence<10>{});
    }
}

TEST_CASE("tensor-product Gauss-Legendre cells are exact per axis and miss at 2n")
{
    // Unequal point counts expose an axis mix-up between points and weights.
    check_cell_rule<1, 1>();
    check_cell_rule<2, 3>();
    check_cell_rule<3, 2>();
    check_cell_rule<5, 4>();
    check_cell_rule<2, 3, 4>();
    check_cell_rule<3, 3, 3>();
    check_cell_rule<4, 1, 2>();
}

TEST_CASE("simplex rules reach their declared degree and miss at the next one")
{

    SUBCASE("rules selected by SimplexIntegrator")
    {
        check_simplex_integrator<1, 1>(1, "midpoint rule");
        check_simplex_integrator<1, 2>(3, "Gauss-Legendre, 2 points");
        check_simplex_integrator<2, 1>(2, "Dunavant (1985), 3 points");
        check_simplex_integrator<2, 2>(5, "Dunavant (1985), 7 points");
        check_simplex_integrator<3, 1>(2, "Hammer, Marlowe and Stroud (1956), 4 points");
        check_simplex_integrator<3, 2>(2, "Hammer, Marlowe and Stroud (1956), 4 points");
    }

    SUBCASE("rules reachable only through their factory")
    {
        static constexpr auto segment3 = fall_n::gauss::detail::make_segment_3();
        static constexpr auto triangle1 = fall_n::gauss::detail::make_triangle_1();
        static constexpr auto triangle4 = fall_n::gauss::detail::make_triangle_4();
        static constexpr auto tetra1 = fall_n::gauss::detail::make_tetrahedron_1();
        static constexpr auto tetra5 = fall_n::gauss::detail::make_tetrahedron_5();
        check_simplex_rule<1>("make_simplex_rule_1d_3", sum_over(segment3), 5,
                              "Gauss-Legendre, 3 points");
        check_simplex_rule<2>("make_simplex_rule_2d_1", sum_over(triangle1), 1, "centroid rule");
        check_simplex_rule<2>("make_simplex_rule_2d_4", sum_over(triangle4), 3,
                              "Dunavant (1985), 4 points");
        check_simplex_rule<3>("make_simplex_rule_3d_1", sum_over(tetra1), 1, "centroid rule");
        check_simplex_rule<3>("make_simplex_rule_3d_5", sum_over(tetra5), 3,
                              "Keast (1986), 5 points");
    }
}

TEST_CASE("Stroud conical product rules are exact to degree 2n - 1 and miss at 2n")
{
    SUBCASE("segment")
    {
        check_conical_family<1>(std::make_index_sequence<5>{});
    }
    SUBCASE("triangle")
    {
        check_conical_family<2>(std::make_index_sequence<5>{});
    }
    SUBCASE("tetrahedron")
    {
        check_conical_family<3>(std::make_index_sequence<5>{});
    }
}

TEST_CASE("SimplexRule integrates vector and complex integrands component by component")
{
    // The Eigen branch and the generic branch of SimplexRule::operator() take the same points
    // and weights as the scalar branch; each component must equal its scalar integral.
    const fall_n::gauss::SimplexRule<2, 2> rule;
    using Xi = std::span<const double>;
    const double area = rule([](Xi) { return 1.0; });
    const double first = rule([](Xi xi) { return xi[0]; });

    const Eigen::Vector2d v = rule([](Xi xi) { return Eigen::Vector2d(1.0, xi[0]); });
    CHECK(v[0] == doctest::Approx(area).epsilon(1e-14));
    CHECK(v[1] == doctest::Approx(first).epsilon(1e-14));

    const std::complex<double> c = rule([](Xi xi) { return std::complex<double>(1.0, xi[0]); });
    CHECK(c.real() == doctest::Approx(area).epsilon(1e-14));
    CHECK(c.imag() == doctest::Approx(first).epsilon(1e-14));
}
