// Numeric checks for doctest test cases: scalar and matrix closeness that print both values,
// the tolerance and the worst entry, and the observed order of convergence.
#pragma once

#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>

namespace fall_n::test {

/// True when |a - b| <= atol + rtol * max(|a|, |b|).
inline bool near(double a, double b, double rtol, double atol = 0.0) {
    if (std::isnan(a) || std::isnan(b)) return false;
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
Worst worst_entry(const A& x, const B& y) {
    Worst w;
    for (std::size_t i = 0; i < static_cast<std::size_t>(x.rows()); ++i) {
        for (std::size_t j = 0; j < static_cast<std::size_t>(x.cols()); ++j) {
            const double a = x(i, j);
            const double b = y(i, j);
            const double scale = std::max(std::abs(a), std::abs(b));
            const double err = scale > 0.0 ? std::abs(a - b) / scale : std::abs(a - b);
            if (err > w.err || std::isnan(err)) {
                w = {i, j, a, b, err};
                if (std::isnan(err)) return w;
            }
        }
    }
    return w;
}

/// Observed order p from errors on two grids whose size ratio is `ratio` (> 1):
/// p = log(e_coarse / e_fine) / log(ratio).
inline double observed_order(double e_coarse, double e_fine, double ratio) {
    return std::log(e_coarse / e_fine) / std::log(ratio);
}

inline std::string describe(const Worst& w, double rtol) {
    std::ostringstream os;
    os.precision(17);
    os << "worst entry (" << w.row << ", " << w.col << "): " << w.a << " vs " << w.b
       << ", relative difference " << w.err << ", tolerance " << rtol;
    return os.str();
}

}  // namespace fall_n::test

/// Check that two scalars agree to a relative tolerance; prints both values on failure.
#define CHECK_NEAR(a, b, rtol)                                                                \
    do {                                                                                      \
        const double fall_n_a_ = (a);                                                         \
        const double fall_n_b_ = (b);                                                         \
        INFO(#a " = " << fall_n_a_ << ", " #b " = " << fall_n_b_ << ", rtol = " << (rtol));  \
        CHECK(::fall_n::test::near(fall_n_a_, fall_n_b_, (rtol)));                            \
    } while (false)

/// Same as CHECK_NEAR with an absolute floor, for quantities that may be zero.
#define CHECK_NEAR_ABS(a, b, rtol, atol)                                                      \
    do {                                                                                      \
        const double fall_n_a_ = (a);                                                         \
        const double fall_n_b_ = (b);                                                         \
        INFO(#a " = " << fall_n_a_ << ", " #b " = " << fall_n_b_ << ", rtol = " << (rtol)     \
                      << ", atol = " << (atol));                                              \
        CHECK(::fall_n::test::near(fall_n_a_, fall_n_b_, (rtol), (atol)));                    \
    } while (false)

/// Check two matrices or vectors entry by entry; prints the worst entry on failure.
#define CHECK_MATRIX_NEAR(A, B, rtol)                                                         \
    do {                                                                                      \
        REQUIRE((A).rows() == (B).rows());                                                    \
        REQUIRE((A).cols() == (B).cols());                                                    \
        const auto fall_n_w_ = ::fall_n::test::worst_entry((A), (B));                         \
        INFO(::fall_n::test::describe(fall_n_w_, (rtol)));                                    \
        CHECK(fall_n_w_.err <= (rtol));                                                       \
    } while (false)
