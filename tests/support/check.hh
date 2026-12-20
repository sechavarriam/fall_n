// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Checks for doctest test cases: scalar and matrix closeness that print both values, the
// tolerance and the worst entry, the observed order of convergence, and the kind of the
// fall_n::Error that a call throws.
#pragma once

#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include <fall_n/Error.hh>

namespace fall_n::test {

/// True when |a - b| <= atol + rtol * max(|a|, |b|).
inline bool nearly_equal(double a, double b, double rtol, double atol = 0.0)
{
    if (std::isnan(a) || std::isnan(b))
        return false;
    return std::abs(a - b) <= atol + rtol * std::max(std::abs(a), std::abs(b));
}

/// The entry where two equally sized matrices or vectors differ most, relative to the
/// larger magnitude of the pair (absolute difference when both are zero).
struct Worst {
    std::size_t row = 0;
    std::size_t col = 0;
    double a = 0.0;
    double b = 0.0;
    double err = 0.0;
};

template <class A, class B>
Worst worst_entry(const A& x, const B& y)
{
    Worst w;
    for (std::size_t i = 0; i < static_cast<std::size_t>(x.rows()); ++i) {
        for (std::size_t j = 0; j < static_cast<std::size_t>(x.cols()); ++j) {
            const double a = x(i, j);
            const double b = y(i, j);
            const double scale = std::max(std::abs(a), std::abs(b));
            const double err = scale > 0.0 ? std::abs(a - b) / scale : std::abs(a - b);
            if (err > w.err || std::isnan(err)) {
                w = {i, j, a, b, err};
                if (std::isnan(err))
                    return w;
            }
        }
    }
    return w;
}

/// Observed order p from errors on two grids whose size ratio is `ratio` (> 1):
/// p = log(e_coarse / e_fine) / log(ratio).
inline double observed_order(double e_coarse, double e_fine, double ratio)
{
    return std::log(e_coarse / e_fine) / std::log(ratio);
}

inline std::string describe(const Worst& w, double rtol)
{
    std::ostringstream os;
    os.precision(17);
    os << "worst entry (" << w.row << ", " << w.col << "): " << w.a << " vs " << w.b
       << ", relative difference " << w.err << ", tolerance " << rtol;
    return os.str();
}

/// What a call threw: the kind and message of a fall_n::Error, or a description of anything
/// else (no kind).
struct Thrown {
    std::optional<ErrorKind> kind; ///< kind of the fall_n::Error; empty for anything else
    std::string what;              ///< what() of the exception, or a description
};

/// Calls f once and reports what it threw.
template <class F>
Thrown thrown_by(F&& f)
{
    try {
        std::forward<F>(f)();
    } catch (const Error& e) {
        return {e.kind(), e.what()};
    } catch (const std::exception& e) {
        return {std::nullopt, std::string{"an exception that is not a fall_n::Error: "} + e.what()};
    } catch (...) {
        return {std::nullopt, "an exception that is not a std::exception"};
    }
    return {std::nullopt, "no exception"};
}

inline std::string describe(const Thrown& t)
{
    if (!t.kind)
        return t.what;
    return "fall_n::Error of kind " + std::string{util::to_string(*t.kind)} + ": " + t.what;
}

} // namespace fall_n::test

/// Check that two scalars agree to a relative tolerance; prints both values on failure.
#define CHECK_NEAR(a, b, rtol)                                                                     \
    do {                                                                                           \
        const double fall_n_a_ = (a);                                                              \
        const double fall_n_b_ = (b);                                                              \
        INFO(#a " = " << fall_n_a_ << ", " #b " = " << fall_n_b_ << ", rtol = " << (rtol));        \
        CHECK(::fall_n::test::nearly_equal(fall_n_a_, fall_n_b_, (rtol)));                         \
    } while (false)

/// Same as CHECK_NEAR with an absolute floor, for quantities that may be zero.
#define CHECK_NEAR_ABS(a, b, rtol, atol)                                                           \
    do {                                                                                           \
        const double fall_n_a_ = (a);                                                              \
        const double fall_n_b_ = (b);                                                              \
        INFO(#a " = " << fall_n_a_ << ", " #b " = " << fall_n_b_ << ", rtol = " << (rtol)          \
                      << ", atol = " << (atol));                                                   \
        CHECK(::fall_n::test::nearly_equal(fall_n_a_, fall_n_b_, (rtol), (atol)));                 \
    } while (false)

/// Check two matrices or vectors entry by entry; prints the worst entry on failure.
#define CHECK_MATRIX_NEAR(A, B, rtol)                                                              \
    do {                                                                                           \
        REQUIRE((A).rows() == (B).rows());                                                         \
        REQUIRE((A).cols() == (B).cols());                                                         \
        const auto fall_n_w_ = ::fall_n::test::worst_entry((A), (B));                              \
        INFO(::fall_n::test::describe(fall_n_w_, (rtol)));                                         \
        CHECK(fall_n_w_.err <= (rtol));                                                            \
    } while (false)

/// Check that an expression throws a fall_n::Error of the given kind; prints what it threw
/// otherwise. The expression is evaluated once.
#define CHECK_THROWS_KIND(expr, expected_kind)                                                     \
    do {                                                                                           \
        const auto fall_n_t_ = ::fall_n::test::thrown_by([&] { static_cast<void>(expr); });        \
        INFO(#expr " threw " << ::fall_n::test::describe(fall_n_t_));                              \
        CHECK((fall_n_t_.kind == std::optional<::fall_n::ErrorKind>{expected_kind}));              \
    } while (false)

/// Same as CHECK_THROWS_KIND, and what() must equal message.
#define CHECK_THROWS_WITH_KIND(expr, message, expected_kind)                                       \
    do {                                                                                           \
        const auto fall_n_t_ = ::fall_n::test::thrown_by([&] { static_cast<void>(expr); });        \
        INFO(#expr " threw " << ::fall_n::test::describe(fall_n_t_));                              \
        CHECK((fall_n_t_.kind == std::optional<::fall_n::ErrorKind>{expected_kind}));              \
        CHECK(fall_n_t_.what == std::string{message});                                             \
    } while (false)
